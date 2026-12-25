import os, json, argparse, cv2, torch
import numpy as np
from tqdm import tqdm
from geomloss import SamplesLoss as _OrigSamplesLoss

# Global patch geomloss (aman dari FP16 NaN/Inf & Zero-Diameter)
_orig_sl_forward = _OrigSamplesLoss.forward
def _safe_sl_forward(self, *args, **kwargs):
    with torch.autocast("cuda", enabled=False):
        clean_args = []
        for a in args:
            if torch.is_tensor(a):
                a = torch.nan_to_num(a.float(), nan=0.0, posinf=1e4, neginf=-1e4)
                if a.numel() == 0:
                    return torch.tensor(0.0, device=a.device, requires_grad=True)
                if (a.max() - a.min()).item() < 1e-6:
                    a = a + 1e-4 * torch.randn_like(a)
            clean_args.append(a)
        return _orig_sl_forward(self, *clean_args, **kwargs)
_OrigSamplesLoss.forward = _safe_sl_forward

import run_inference
from run_inference import inference_single_image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1)
    parser.add_argument("--gpu_label", type=str, default="GPU")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Optimasi VRAM: UNet FP16, VAE & DINOv2 tetap FP32 agar tidak kotak hitam
    run_inference.model.eval()
    run_inference.model.requires_grad_(False)
    for _m in run_inference.model.modules():
        if isinstance(_m, (torch.nn.Linear, torch.nn.Conv2d)):
            _m.half()
    run_inference.model.first_stage_model.float()
    run_inference.model.cond_stage_model.float()

    _orig_decode = run_inference.model.decode_first_stage
    _orig_encode = run_inference.model.encode_first_stage
    _orig_get_cond = run_inference.model.get_learned_conditioning

    def _safe_decode(z, *a, **kw):
        with torch.autocast("cuda", enabled=False):
            return _orig_decode(z.float(), *a, **kw)
    def _safe_encode(x, *a, **kw):
        with torch.autocast("cuda", enabled=False):
            return _orig_encode(x.float(), *a, **kw)
    def _safe_get_cond(c, *a, **kw):
        with torch.autocast("cuda", enabled=False):
            if torch.is_tensor(c):
                c = c.float()
            out = _orig_get_cond(c, *a, **kw)
            return torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)

    run_inference.model.decode_first_stage = _safe_decode
    run_inference.model.encode_first_stage = _safe_encode
    run_inference.model.get_learned_conditioning = _safe_get_cond
    import gc; gc.collect(); torch.cuda.empty_cache()
    if args.gpu_label == "GPU 0": open("/tmp/gpu0_ready", "w").write("ok")

    with open(args.manifest, "r") as f:
        tasks = json.load(f)[args.start:args.end]

    print(f"[{args.gpu_label}] Memproses {len(tasks)} gambar (indeks {args.start} s/d {args.end - 1})...")
    for item in tqdm(tasks, desc=args.gpu_label):
        out_path = os.path.join(args.out_dir, item["out_name"])
        if os.path.exists(out_path):
            continue

        bg_img = cv2.cvtColor(cv2.imread(item["normal"]), cv2.COLOR_BGR2RGB)
        ref_img = cv2.cvtColor(cv2.imread(item["reference"]), cv2.COLOR_BGR2RGB)
        ref_mask = (cv2.imread(item["ref_mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        tar_mask = (cv2.imread(item["target_mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)

        with torch.autocast("cuda", dtype=torch.float16):
            gen_img = inference_single_image(ref_img, ref_mask, bg_img, tar_mask)

        if isinstance(gen_img, (tuple, list)):
            gen_img = gen_img[0]
        gen_img = np.clip(np.asarray(gen_img), 0, 255).astype(np.uint8)
        cv2.imwrite(out_path, cv2.cvtColor(gen_img, cv2.COLOR_RGB2BGR))
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
