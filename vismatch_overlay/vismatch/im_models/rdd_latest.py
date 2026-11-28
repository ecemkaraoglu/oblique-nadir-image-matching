import copy
import importlib
import os
import sys
import types
from pathlib import Path

import torch

from vismatch import BaseMatcher

_ALIAS = "_rdd_latest_src"

_DEFAULT_RDD_LATEST_DIR = Path(__file__).resolve().parents[3] / "rdd_latest"
RDD_LATEST_DIR = Path(os.environ.get("RDD_LATEST_DIR", _DEFAULT_RDD_LATEST_DIR)).resolve()
WEIGHTS_RDD = RDD_LATEST_DIR / "weights" / "rdd.pth"
WEIGHTS_LG = RDD_LATEST_DIR / "weights" / "rdd_lg.pth"

_INV_TEMPERATURE = 20
_MATCH_THR = 0.01


def _import_upstream():
    src_dir = RDD_LATEST_DIR / "src"
    if not (src_dir / "RDD.py").is_file():
        raise FileNotFoundError(
            f"Upstream RDD code not found at {src_dir}. Clone https://github.com/xtcpete/rdd into "
            f"{RDD_LATEST_DIR} or set the RDD_LATEST_DIR environment variable."
        )
    if _ALIAS not in sys.modules:
        pkg = types.ModuleType(_ALIAS)
        pkg.__path__ = [str(src_dir)]
        pkg.__package__ = _ALIAS
        sys.modules[_ALIAS] = pkg
    rdd_mod = importlib.import_module(f"{_ALIAS}.RDD")
    matchers_mod = importlib.import_module(f"{_ALIAS}.matchers")
    return rdd_mod, matchers_mod


_rdd_mod, _matchers_mod = _import_upstream()


def _torch_load_full(path):
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _build_upstream_rdd(weights_path, device):
    if not Path(weights_path).is_file():
        raise FileNotFoundError(f"RDD weights not found: {weights_path}")

    checkpoint = _torch_load_full(weights_path)
    ckpt_config = None
    if isinstance(checkpoint, dict):
        ckpt_config = checkpoint.get("hyper_parameters", {}).get("model_config")
    config = copy.deepcopy(_rdd_mod._resolve_build_config(config=ckpt_config))
    config["descriptor"]["pretrain_backbone"] = False

    original_load = torch.load

    def _load_full(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = _load_full
    try:
        model = _rdd_mod.build(config=config, weights=str(weights_path))
    finally:
        torch.load = original_load

    model = model.to(device)
    model.eval()
    return model, config


class RDDLatestMatcher(BaseMatcher):

    def __init__(self, device="cpu", mode="sparse", anchor="mnn", *args, **kwargs):
        super().__init__(device, **kwargs)
        assert mode in ["sparse", "dense"], "Mode must be 'sparse' or 'dense'"
        assert anchor in ["mnn"], "Only the upstream default anchor 'mnn' is supported here"
        self.mode = mode
        self.anchor = anchor
        self.thresh = _MATCH_THR

        self.rdd, self.rdd_config = _build_upstream_rdd(WEIGHTS_RDD, device)
        self.sparse_matcher = _matchers_mod.DualSoftmaxMatcher(inv_temperature=_INV_TEMPERATURE, thr=_MATCH_THR)
        self.dense_matcher = _matchers_mod.DenseMatcher(inv_temperature=_INV_TEMPERATURE, thr=_MATCH_THR)

        max_kpts = kwargs.get("max_num_keypoints", None)
        if max_kpts is not None and max_kpts != self.rdd.top_k:
            self.rdd.top_k = max_kpts
            self.rdd.set_softdetect(top_k=max_kpts, scores_th=self.rdd.detection_threshold)

    @staticmethod
    def _batch(img):
        return img[None] if img.dim() == 3 else img

    def _forward(self, img0, img1):
        img0, img1 = self._batch(img0), self._batch(img1)

        if self.mode == "sparse":
            out0 = self.rdd.extract(img0)[0]
            out1 = self.rdd.extract(img1)[0]
            mkpts0, mkpts1, _ = self.sparse_matcher(out0, out1, self.thresh)
        else:
            out0 = self.rdd.extract_dense(img0)[0]
            out1 = self.rdd.extract_dense(img1)[0]
            mkpts0, mkpts1, _ = self.dense_matcher(
                out0, out1, self.thresh, err_thr=self.rdd.stride, anchor=self.anchor
            )

        return mkpts0, mkpts1, out0["keypoints"], out1["keypoints"], out0["descriptors"], out1["descriptors"]


class RDDLatestLightGlueMatcher(RDDLatestMatcher):

    def __init__(self, device="cpu", *args, **kwargs):
        super().__init__(device, mode="sparse", *args, **kwargs)
        if not WEIGHTS_LG.is_file():
            raise FileNotFoundError(f"RDD LightGlue weights not found: {WEIGHTS_LG}")

        lg_conf = {
            "name": "lightglue",
            "input_dim": 256,
            "descriptor_dim": 256,
            "add_scale_ori": False,
            "n_layers": 9,
            "num_heads": 4,
            "flash": True,
            "mp": False,
            "filter_threshold": 0.01,
            "depth_confidence": -1,
            "width_confidence": -1,
            "weights": str(WEIGHTS_LG),
        }
        original_load = torch.load

        def _load_full(*a, **k):
            k.setdefault("weights_only", False)
            return original_load(*a, **k)

        torch.load = _load_full
        try:
            self.lightglue = _matchers_mod.LightGlue("rdd", **lg_conf).to(self.device).eval()
        finally:
            torch.load = original_load
        self._verify_lightglue_weights()

    def _verify_lightglue_weights(self):
        sd = _torch_load_full(WEIGHTS_LG)
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]
        for i in range(self.lightglue.conf.n_layers):
            for old, new in ((f"self_attn.{i}", f"transformers.{i}.self_attn"),
                             (f"cross_attn.{i}", f"transformers.{i}.cross_attn")):
                sd = {k.replace(old, new): v for k, v in sd.items()}
        param_names = {n for n, _ in self.lightglue.named_parameters()}
        missing = sorted(param_names - set(sd.keys()))
        if missing:
            raise RuntimeError(
                f"{len(missing)}/{len(param_names)} LightGlue parameters were not found in {WEIGHTS_LG} "
                f"(first few: {missing[:5]}). The matcher would run with random weights; aborting."
            )

    def _forward(self, img0, img1):
        img0, img1 = self._batch(img0), self._batch(img1)

        out0 = self.rdd.extract(img0)[0]
        out1 = self.rdd.extract(img1)[0]

        pred = {
            "image0": {
                "keypoints": out0["keypoints"][None],
                "descriptors": out0["descriptors"][None],
                "image_size": torch.tensor(img0.shape[-2:])[None],
            },
            "image1": {
                "keypoints": out1["keypoints"][None],
                "descriptors": out1["descriptors"][None],
                "image_size": torch.tensor(img1.shape[-2:])[None],
            },
        }
        with torch.no_grad():
            pred.update(self.lightglue({**pred}))

        kpts0 = pred["image0"]["keypoints"][0]
        kpts1 = pred["image1"]["keypoints"][0]
        matches = pred["matches"][0]
        conf = pred["scores"][0]

        mkpts0 = kpts0[matches[..., 0]]
        mkpts1 = kpts1[matches[..., 1]]
        valid = conf > self.thresh
        mkpts0, mkpts1 = mkpts0[valid], mkpts1[valid]

        return mkpts0, mkpts1, out0["keypoints"], out1["keypoints"], out0["descriptors"], out1["descriptors"]
