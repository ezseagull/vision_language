"""Q-Bound M2-DTC: Dual-Space Temporal-Causal Grounding (0 LLM, 0 GT temporal).

Combines:
1. Pretrained CLIP ViT-L/14 text-video alignment on cached CLIP-L [T, 768] frames
   with the NExT-QA domain-adapted Q-Bound M2 frame evidence (Dual-Space Fusion).
2. Zero-LLM syntactic anchor-clause extraction for 'after'/'before' questions
   followed by a Decaying Causal Temporal Kernel that localizes the target event
   immediately after/before the anchor without overshooting toward video edges.
3. Projection onto the locked 56-window bank for unmodified C4 + MBR decoding.
"""

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pipeline import m2_mbr


_AFTER_RE = re.compile(r"\bafter\b")
_BEFORE_RE = re.compile(r"\bbefore\b")


def zscore_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise z-score normalization with finite guard."""
    arr = np.asarray(x, dtype=np.float64)
    mean = arr.mean(axis=-1, keepdims=True)
    std = np.maximum(arr.std(axis=-1, keepdims=True), eps)
    return (arr - mean) / std


def parse_temporal_anchor(question_text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract (direction, anchor_clause) for unambiguous 'after'/'before' questions.

    Returns (None, None) when neither or both connectives appear, or when the
    extracted anchor clause has fewer than two words.
    """
    q = str(question_text).strip()
    ql = q.lower()
    m_after = _AFTER_RE.search(ql)
    m_before = _BEFORE_RE.search(ql)
    if m_after and not m_before:
        direction, match = "after", m_after
    elif m_before and not m_after:
        direction, match = "before", m_before
    else:
        return None, None
    anchor = q[match.end():].strip(" ,?.;:")
    if len(anchor.split()) < 2:
        return None, None
    return direction, anchor


def build_decay_kernels(T: int = m2_mbr.T, sigma: float = 6.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build [T, T] directional exponentially-decaying causal temporal kernels.

    K_after[t, tau]  = exp(-(t - tau) / sigma) if t > tau else 0
    K_before[t, tau] = exp(-(tau - t) / sigma) if tau > t else 0
    """
    if sigma <= 0:
        raise ValueError(f"DTC decay sigma must be > 0, got {sigma}.")
    t_grid = np.arange(T, dtype=np.float64)
    dt = t_grid[:, None] - t_grid[None, :]
    k_after = np.where(dt > 0, np.exp(-dt / float(sigma)), 0.0)
    k_before = np.where(dt < 0, np.exp(dt / float(sigma)), 0.0)
    return k_after, k_before


class CLIPTextAlignmentEncoder:
    """Frozen CLIP ViT-L/14 text encoder (text tower + text_projection only).

    Deduplicates queries and caches normalized 768-d embeddings in memory so
    repeated validation/test epochs incur near-zero overhead.
    """

    def __init__(
        self,
        model_id: str = "openai/clip-vit-large-patch14",
        device=None,
        batch_size: int = 512,
    ) -> None:
        self.model_id = str(model_id)
        self.device = device
        self.batch_size = int(batch_size)
        self._tokenizer = None
        self._text_model = None
        self._text_projection = None
        self._cache: Dict[str, np.ndarray] = {}

    def _ensure_loaded(self) -> None:
        if self._text_model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPTokenizer
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._tokenizer = CLIPTokenizer.from_pretrained(self.model_id)
        clip_full = CLIPModel.from_pretrained(self.model_id)
        self._text_model = clip_full.text_model.to(self.device).eval()
        self._text_projection = clip_full.text_projection.to(self.device).eval()
        for param in self._text_model.parameters():
            param.requires_grad_(False)
        for param in self._text_projection.parameters():
            param.requires_grad_(False)
        del clip_full
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a list of strings into L2-normalized float64 embeddings [N, 768]."""
        if not texts:
            return np.zeros((0, 768), dtype=np.float64)
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            import torch
            import torch.nn.functional as F
            self._ensure_loaded()
            use_fp16 = self.device.type == "cuda"
            with torch.no_grad():
                for start in range(0, len(missing), self.batch_size):
                    chunk = missing[start:start + self.batch_size]
                    inputs = self._tokenizer(
                        chunk,
                        padding=True,
                        truncation=True,
                        max_length=77,
                        return_tensors="pt",
                    ).to(self.device)
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_fp16):
                        out = self._text_model(**inputs)
                        proj = self._text_projection(out.pooler_output)
                    proj = F.normalize(proj.float(), dim=-1, eps=1e-8).cpu().numpy()
                    for text_str, vec in zip(chunk, proj):
                        self._cache[text_str] = vec.astype(np.float32, copy=False)
        return np.stack([self._cache[t] for t in texts], axis=0).astype(np.float64)


def compute_dtc_window_inside(
    *,
    video_frames: np.ndarray,
    m2_inside_6: np.ndarray,
    cra_answers: np.ndarray,
    questions: Sequence[str],
    answer_choices: Sequence[Sequence[str]],
    clip_encoder,
    alpha_m2: float = 0.50,
    sigma: float = 6.0,
    lam_ord: float = 0.35,
    tau_anc: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build [N, 56, 6] DTC window-inside scores for locked C4 + MBR decoding.

    Parameters
    ----------
    video_frames : [N, 32, 768] cached CLIP-L frame features.
    m2_inside_6  : [N, 56, 6] M1 inside window means (col 0 = Q, cols 1..5 = Q+A_j).
    cra_answers  : [N] 0-based CRA predicted answer indices in 0..4.
    questions    : N source question strings.
    answer_choices : N sequences of 5 answer candidate strings (a0..a4).
    clip_encoder : object with .encode(texts) -> [M, 768] L2-normalized embeddings.

    Returns
    -------
    u_dtc_6   : [N, 56, 6] window-inside tensor whose column `1 + cra_answers[i]`
                holds the DTC 56-window inside scores for locked C4+MBR.
    dtc_field : [N, 32] final 32-frame DTC evidence field (for diagnostics/AUC).
    """
    n = len(questions)
    v_raw = np.asarray(video_frames, dtype=np.float64)
    u_m2 = np.asarray(m2_inside_6, dtype=np.float64)
    c_idx = np.asarray(cra_answers, dtype=np.int64)
    if v_raw.shape != (n, m2_mbr.T, 768):
        raise ValueError(f"DTC expects video_frames [N,32,768], got {v_raw.shape}.")
    if u_m2.shape != (n, m2_mbr.N_BANK, 6):
        raise ValueError(f"DTC expects m2_inside_6 [N,56,6], got {u_m2.shape}.")
    if c_idx.shape != (n,) or np.any((c_idx < 0) | (c_idx >= 5)):
        raise ValueError("DTC expects cra_answers in 0..4.")

    # 1. Pretrained CLIP-L text-frame alignment on [Q + A_c]
    v_norm = v_raw / np.maximum(np.linalg.norm(v_raw, axis=-1, keepdims=True), 1e-8)
    qa_texts = [f"{questions[i]} {answer_choices[i][int(c_idx[i])]}" for i in range(n)]
    qa_embs = clip_encoder.encode(qa_texts)  # [N, 768]
    clip_qa_field = np.einsum("ntd,nd->nt", v_norm, qa_embs)  # [N, 32]

    # 2. Reconstruct 32-step M2 field from M1 inside means for CRA's chosen answer
    m2_selected_u = u_m2[np.arange(n), :, 1 + c_idx]  # [N, 56]
    m2_field = m2_selected_u @ m2_mbr._PINV.T         # [N, 32]

    # 3. Dual-Space Fusion (CLIP-L open-vocab + M2 NExT-QA domain adaptation)
    dual = zscore_rows(clip_qa_field)
    if alpha_m2 > 0.0:
        dual = dual + float(alpha_m2) * zscore_rows(m2_field)
    dtc_field = zscore_rows(dual)

    # 4. Decaying Causal Temporal Kernel for 'after' / 'before' questions
    if lam_ord > 0.0:
        parsed_indices: List[int] = []
        parsed_dirs: List[str] = []
        anchor_texts: List[str] = []
        for i in range(n):
            direction, anchor = parse_temporal_anchor(questions[i])
            if direction is not None and anchor is not None:
                parsed_indices.append(i)
                parsed_dirs.append(direction)
                anchor_texts.append(anchor)
        if anchor_texts:
            k_after, k_before = build_decay_kernels(T=m2_mbr.T, sigma=sigma)
            anc_embs = clip_encoder.encode(anchor_texts)  # [M, 768]
            for loc_i, orig_i in enumerate(parsed_indices):
                s_anc = v_norm[orig_i] @ anc_embs[loc_i]  # [32]
                logits = (s_anc - s_anc.max()) / float(tau_anc)
                p_anc = np.exp(logits)
                p_anc /= np.maximum(p_anc.sum(), 1e-12)
                k_vec = (k_after @ p_anc) if parsed_dirs[loc_i] == "after" else (k_before @ p_anc)
                if k_vec.std() > 1e-8:
                    z_ord = (k_vec - k_vec.mean()) / k_vec.std()
                    dtc_field[orig_i] = dtc_field[orig_i] + float(lam_ord) * z_ord

    # 5. Project onto locked 56-window bank for unmodified C4 + MBR decoding
    u_dtc_56 = dtc_field @ m2_mbr._FOOT.astype(np.float64).T  # [N, 56]
    u_dtc_6 = np.zeros((n, m2_mbr.N_BANK, 6), dtype=np.float64)
    u_dtc_6[np.arange(n), :, 1 + c_idx] = u_dtc_56
    return u_dtc_6, dtc_field
