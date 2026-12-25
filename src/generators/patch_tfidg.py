"""Perubahan terhadap repo resmi TF-IDG.
Pakai: python patch_tfidg.py <folder TF-IDG> <folder checkpoint>"""
import os, re, sys

REPO, CKPT = sys.argv[1], sys.argv[2]

# 1. Aktifkan save_memory
cfg_path = f"{REPO}/config.py"
if os.path.exists(cfg_path):
    with open(cfg_path, "r") as f:
        cfg = f.read()
    with open(cfg_path, "w") as f:
        f.write(cfg.replace("save_memory = False", "save_memory = True"))

# 2. Arahkan path checkpoint di configs/anydoor.yaml & run_inference.py
yaml_path = f"{REPO}/configs/anydoor.yaml"
if os.path.exists(yaml_path):
    with open(yaml_path, "r") as f:
        y = f.read()
    y = re.sub(r"weight:.*dinov2.*\.pth", f"weight: {CKPT}/dinov2_vitg14_pretrain.pth", y)
    with open(yaml_path, "w") as f:
        f.write(y)

inf_path = f"{REPO}/run_inference.py"
with open(inf_path, "r") as f:
    i_code = f.read()
i_code = re.sub(r"resume_path\s*=\s*['\"].*?['\"]", f"resume_path = '{CKPT}/epoch=1-step=8687.ckpt'", i_code)
i_code = i_code.replace("pred = cv2.resize(pred, (W2, H2))", "pred = cv2.resize(pred.astype(np.float32), (W2, H2))")
with open(inf_path, "w") as f:
    f.write(i_code)

# 3. Patch CrossAttention ke PyTorch SDPA (hemat VRAM tanpa xformers)
attn_path = f"{REPO}/ldm/modules/attention.py"
with open(attn_path, "r") as f:
    a_code = f.read()
if "_sdpa_cross_attn_forward" not in a_code:
    sdpa_patch = """
import torch.nn.functional as _F_sdpa
_orig_cross_attn_forward = CrossAttention.forward
def _sdpa_cross_attn_forward(self, x, context=None, mask=None):
    if mask is not None:
        return _orig_cross_attn_forward(self, x, context=context, mask=mask)
    h = self.heads
    q = self.to_q(x)
    context = x if context is None else context
    k = self.to_k(context)
    v = self.to_v(context)
    q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (q, k, v))
    out = _F_sdpa.scaled_dot_product_attention(q, k, v)
    out = rearrange(out, 'b h n d -> b n (h d)')
    return self.to_out(out)
CrossAttention.forward = _sdpa_cross_attn_forward
"""
    with open(attn_path, "a") as f:
        f.write(sdpa_patch)

# 4. Patch proteksi NaN pada guidance di cldm/ddim_hacked.py
ddim_path = f"{REPO}/cldm/ddim_hacked.py"
with open(ddim_path, "r") as f:
    d_lines = f.readlines()
if "guidance = torch.nan_to_num(guidance" not in "".join(d_lines):
    new_lines, inside_call, base_indent = [], False, ""
    for line in d_lines:
        new_lines.append(line)
        if "guidance, loss_edit = self.guidance_appearance(" in line:
            inside_call = True
            base_indent = line[:len(line) - len(line.lstrip())]
        elif inside_call and "un_cond=unconditional_conditioning, distance_mask=distance_mask)" in line:
            new_lines.append(
                f"{base_indent}guidance = torch.nan_to_num(guidance, nan=0.0, posinf=0.0, neginf=0.0).clamp(-5.0, 5.0)\n"
            )
            inside_call = False
    with open(ddim_path, "w") as f:
        f.writelines(new_lines)

# 5. Muat checkpoint ke RAM CPU
with open(inf_path) as f:
    code = f.read()
code = code.replace("location='cuda'", "location='cpu'").replace('location="cuda"', 'location="cpu"')
with open(inf_path, "w") as f:
    f.write(code)

# 6. mmap agar loading checkpoint hemat RAM
model_py = f"{REPO}/cldm/model.py"
with open(model_py) as f:
    m_code = f.read()
if "mmap=True" not in m_code:
    m_code = m_code.replace(
        "torch.load(ckpt_path, map_location=torch.device(location))",
        "torch.load(ckpt_path, map_location=torch.device(location), mmap=True)")
    with open(model_py, "w") as f:
        f.write(m_code)
print("Patch TF-IDG selesai.")
