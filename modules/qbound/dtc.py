"""Q-Bound M2-DTC v2 + G-CTCK: Generalized Continuous-Time Causal Grounding (0 LLM, 0 GT temporal).

Combines four zero-LLM, zero-temporal-GT, 100% inductive components over the
locked 56-window bank and C4 + MBR seconds decoder:
1. Dual-Space Fusion (v1): Pretrained CLIP ViT-L/14 text-video alignment on
   cached CLIP-L [T, 768] frames fused with NExT-QA domain-adapted Q-Bound M2
   frame evidence.
2. Priority #1 (WHAT — Grounded PMI-Debiased CLIP-L Uncertainty-Gated QA):
   Temporally pools CLIP-L answer similarities using Q-only + directional
   causal-kernel weights (after/before only, avoiding anchor lock-in on
   simultaneous clauses), subtracts the Train-only global video mean (PMI
   debiasing), and fuses with CRA answer logits weighted by CRA normalized
   Shannon entropy.
3. G-CTCK + Priority #3a (WHERE — Generalized Continuous-Time Causal Kernel):
   Operates on real sampled-frame timestamps normalized to u_i in [0, 1]
   (scale-invariant to T and FPS) across three temporal relation families
   (after/following/once/as soon as, before/prior to/until, and mid-sentence
   when/while/during) with one unified weight `lam_ord`, Zero-Injection Default
   for non-relational questions, and BoundaryGuard against C4 boundary priors.
4. Priority #2a (WHERE — Evidence-Concentration Adaptive Beta):
   Modulates the C4 temporal evidence temperature beta_i per question based on
   1 - H_norm(softmax(z)) using unsupervised BatchNorm-style calibration stats
   (med_c_ev, std_c_ev) estimated on Val (0 labels) and transferred read-only
   to Test.
"""

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pipeline import m2_mbr


_LEGACY_AFTER_RE = re.compile(r"\bafter\b")
_LEGACY_BEFORE_RE = re.compile(r"\bbefore\b")
_GCTCK_AFTER_RE = re.compile(r"\b(?:after|following|once|as soon as)\b")
_GCTCK_BEFORE_RE = re.compile(r"\b(?:before|prior to|until)\b")
_GCTCK_SIMUL_RE = re.compile(r"\b(?:when|while|during)\b")
_WORD_RE = re.compile(r"[a-z']+")
_SPAN_LEN = (m2_mbr._E - m2_mbr._S).astype(np.float64)

# Default continuous-time kernel scales (equivalent to 6/32 and 3.2/32 at T=32).
DEFAULT_SIGMA_U = 6.0 / 32.0
DEFAULT_SIGMA_0 = 0.10
DEFAULT_P2A_MAX_BETA = 2.5


def zscore_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise z-score normalization with finite guard."""
    arr = np.asarray(x, dtype=np.float64)
    mean = arr.mean(axis=-1, keepdims=True)
    std = np.maximum(arr.std(axis=-1, keepdims=True), eps)
    return (arr - mean) / std


def normalize_timestamps(
    timestamps: Optional[np.ndarray],
    n: int,
    T: int = m2_mbr.T,
) -> np.ndarray:
    """Convert [N, T] real frame timestamps to normalized u in [0, 1] per sample.

    Falls back to uniform linspace(0, 1, T) when timestamps is None.
    """
    if timestamps is None:
        return np.broadcast_to(np.linspace(0.0, 1.0, T, dtype=np.float64), (n, T)).copy()
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.shape != (n, T) or not np.isfinite(ts).all():
        raise ValueError(f"Expected finite timestamps [{n}, {T}], got {ts.shape}.")
    t0 = ts[:, :1]
    dur = np.maximum(ts[:, -1:] - t0, 1e-8)
    return (ts - t0) / dur


def parse_temporal_anchor(
    question_text: str,
    *,
    allow_simul: bool = True,
    legacy_two_word: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Extract (direction, anchor_clause) with Zero-Injection Default.

    Supports three relation families when `legacy_two_word=False`:
      - "after"  : after | following | once | as soon as
      - "before" : before | prior to | until
      - "simul"  : mid-sentence when | while | during (when `allow_simul=True`)

    Returns (None, None) when conflicting directional cues appear, when a
    simultaneous cue starts the question ("When did..."), or when the extracted
    anchor clause has fewer than two words.
    """
    q = str(question_text).strip()
    ql = q.lower()
    if legacy_two_word:
        m_after = _LEGACY_AFTER_RE.search(ql)
        m_before = _LEGACY_BEFORE_RE.search(ql)
        m_simul = None
    else:
        m_after = _GCTCK_AFTER_RE.search(ql)
        m_before = _GCTCK_BEFORE_RE.search(ql)
        m_simul = _GCTCK_SIMUL_RE.search(ql) if allow_simul else None

    if m_after and m_before:
        return None, None
    if m_after:
        direction, match = "after", m_after
    elif m_before:
        direction, match = "before", m_before
    elif m_simul:
        # Skip leading "When ..." timestamp-seeking questions (no anchor clause).
        if m_simul.start() == 0:
            return None, None
        direction, match = "simul", m_simul
    else:
        return None, None

    anchor = q[match.end():].strip(" ,?.;:")
    if len(anchor.split()) < 2:
        return None, None
    return direction, anchor


def build_decay_kernels(T: int = m2_mbr.T, sigma: float = 6.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build [T, T] discrete step-index exponentially-decaying causal kernels (legacy mode)."""
    if sigma <= 0:
        raise ValueError(f"DTC decay sigma must be > 0, got {sigma}.")
    t_grid = np.arange(T, dtype=np.float64)
    dt = t_grid[:, None] - t_grid[None, :]
    k_after = np.where(dt > 0, np.exp(-dt / float(sigma)), 0.0)
    k_before = np.where(dt < 0, np.exp(dt / float(sigma)), 0.0)
    return k_after, k_before


def build_continuous_kernel(
    u: np.ndarray,
    direction: str,
    *,
    sigma_u: float = DEFAULT_SIGMA_U,
    sigma_0: float = DEFAULT_SIGMA_0,
) -> np.ndarray:
    """Build [T, T] scale-invariant continuous-time kernel on normalized timestamps u in [0, 1]."""
    if sigma_u <= 0 or sigma_0 <= 0:
        raise ValueError(f"Continuous kernel scales must be > 0, got sigma_u={sigma_u}, sigma_0={sigma_0}.")
    du = u[:, None] - u[None, :]
    if direction == "after":
        return np.where(du > 0, np.exp(-du / float(sigma_u)), 0.0)
    if direction == "before":
        return np.where(du < 0, np.exp(du / float(sigma_u)), 0.0)
    if direction == "simul":
        return np.exp(-np.abs(du) / float(sigma_0))
    raise ValueError(f"Unknown temporal relation direction: {direction}")


def _boundary_flags_and_prior(
    questions: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute C4 boundary flags (is_begin, is_end) and locked [N, 496] prior."""
    tokens = [set(_WORD_RE.findall(str(q).lower())) for q in questions]
    is_begin = np.asarray([bool(w & m2_mbr._BEGIN) for w in tokens], dtype=bool)
    is_end = np.asarray([bool(w & m2_mbr._END) for w in tokens], dtype=bool) & ~is_begin
    c4_prior = -16.0 * (
        is_begin.astype(np.float64)[:, None] * m2_mbr._CENTER[None, :]
        + is_end.astype(np.float64)[:, None] * (1.0 - m2_mbr._CENTER[None, :])
    )
    return is_begin, is_end, c4_prior


def _extract_anchor_distributions(
    v_norm: np.ndarray,
    questions: Sequence[str],
    clip_encoder,
    *,
    tau_anc: float = 0.05,
    allow_simul: bool = True,
    legacy_two_word: bool = False,
) -> Tuple[Dict[int, np.ndarray], Dict[int, str]]:
    """Parse temporal anchors and compute softmax anchor distributions p_anc."""
    if tau_anc <= 0:
        raise ValueError(f"DTC tau_anc must be > 0, got {tau_anc}.")
    parsed_indices: List[int] = []
    parsed_dirs: List[str] = []
    anchor_texts: List[str] = []
    for i, q in enumerate(questions):
        direction, anchor = parse_temporal_anchor(
            q, allow_simul=allow_simul, legacy_two_word=legacy_two_word,
        )
        if direction is not None and anchor is not None:
            parsed_indices.append(i)
            parsed_dirs.append(direction)
            anchor_texts.append(anchor)

    p_anc_by_idx: Dict[int, np.ndarray] = {}
    dir_by_idx: Dict[int, str] = {}
    if anchor_texts:
        anc_embs = clip_encoder.encode(anchor_texts)  # [M, 768]
        for loc_i, orig_i in enumerate(parsed_indices):
            s_anc = v_norm[orig_i] @ anc_embs[loc_i]  # [T]
            logits = (s_anc - s_anc.max()) / float(tau_anc)
            p_anc = np.exp(logits)
            p_anc /= np.maximum(p_anc.sum(), 1e-12)
            p_anc_by_idx[orig_i] = p_anc
            dir_by_idx[orig_i] = parsed_dirs[loc_i]
    return p_anc_by_idx, dir_by_idx


def _apply_causal_kernel_inplace(
    field: np.ndarray,
    p_anc_by_idx: Dict[int, np.ndarray],
    dir_by_idx: Dict[int, str],
    is_begin: np.ndarray,
    is_end: np.ndarray,
    *,
    u_time: Optional[np.ndarray] = None,
    use_continuous_time: bool = True,
    sigma: float = 6.0,
    sigma_u: float = DEFAULT_SIGMA_U,
    sigma_0: float = DEFAULT_SIGMA_0,
    lam_ord: float = 0.35,
    boundary_guard: bool = True,
    allow_simul: bool = True,
) -> None:
    """Add temporal-causal kernel to a [N, T] evidence field in place.

    When `allow_simul=False` (used for Priority #1 Q-only pooling), skips
    simultaneous ("simul") anchors so only directional after/before anchors
    shift the QA pooling distribution.
    """
    if lam_ord <= 0.0 or not p_anc_by_idx:
        return
    T = field.shape[1]
    if not use_continuous_time:
        k_after, k_before = build_decay_kernels(T=T, sigma=sigma)
        t_grid = np.arange(T, dtype=np.float64)
        k_simul_step = np.exp(-np.abs(t_grid[:, None] - t_grid[None, :]) / (float(sigma_0) * float(T)))
    else:
        if u_time is None:
            u_time = normalize_timestamps(None, field.shape[0], T)

    for orig_i, p_anc in p_anc_by_idx.items():
        direction = dir_by_idx[orig_i]
        if direction == "simul" and not allow_simul:
            continue
        if boundary_guard and (
            (direction == "after" and bool(is_begin[orig_i]))
            or (direction == "before" and bool(is_end[orig_i]))
        ):
            continue
        if use_continuous_time:
            K = build_continuous_kernel(u_time[orig_i], direction, sigma_u=sigma_u, sigma_0=sigma_0)
        else:
            K = k_after if direction == "after" else (k_before if direction == "before" else k_simul_step)
        k_vec = K @ p_anc
        std_k = float(k_vec.std())
        if std_k > 1e-8:
            z_ord = (k_vec - k_vec.mean()) / std_k
            field[orig_i] = field[orig_i] + float(lam_ord) * z_ord


def compute_train_video_global_mean(train_dataset) -> np.ndarray:
    """Compute the [768] global mean L2-normalized CLIP-L frame vector over unique Train videos.

    Strictly inductive: reads only the training split (never Val or Test).
    """
    if not hasattr(train_dataset, "data") or "video_id" not in train_dataset.data:
        raise ValueError("train_dataset must expose .data['video_id'] to compute PMI mean.")
    train_vids = train_dataset.data["video_id"].astype(str).str.strip().tolist()
    seen_v = set()
    vid_means: List[np.ndarray] = []
    for idx, vid in enumerate(train_vids):
        if vid in seen_v:
            continue
        seen_v.add(vid)
        vf = train_dataset[idx]["video_frames"]
        vf_np = vf.detach().cpu().numpy() if hasattr(vf, "detach") else np.asarray(vf)
        vf_np = np.asarray(vf_np, dtype=np.float64)
        if vf_np.ndim != 2 or vf_np.shape[-1] != 768:
            raise ValueError(f"Expected [T, 768] CLIP-L train video frames, got {vf_np.shape}.")
        vf_norm = vf_np / np.maximum(np.linalg.norm(vf_np, axis=-1, keepdims=True), 1e-8)
        vid_means.append(vf_norm.mean(axis=0))
    if not vid_means:
        raise RuntimeError("No training videos found when computing PMI global video mean.")
    return np.mean(vid_means, axis=0).astype(np.float64)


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


def compute_p1_grounded_answers(
    *,
    v_norm: np.ndarray,
    cra_logits: np.ndarray,
    questions: Sequence[str],
    answer_choices: Sequence[Sequence[str]],
    clip_encoder,
    v_glob_mean: np.ndarray,
    p_anc_by_idx: Dict[int, np.ndarray],
    dir_by_idx: Dict[int, str],
    is_begin: np.ndarray,
    is_end: np.ndarray,
    u_time: Optional[np.ndarray] = None,
    use_continuous_time: bool = True,
    sigma: float = 6.0,
    sigma_u: float = DEFAULT_SIGMA_U,
    sigma_0: float = DEFAULT_SIGMA_0,
    lam_ord: float = 0.35,
    boundary_guard: bool = True,
    p1_weight: float = 1.0,
    p1_q_temp: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Priority #1: Grounded PMI-Debiased CLIP-L Uncertainty-Gated QA.

    Uses directional (after/before) causal anchors only (`allow_simul=False`)
    so simultaneous anchor clauses do not distort QA pooling.
    """
    n = len(questions)
    lg = np.asarray(cra_logits, dtype=np.float64)
    v_mean = np.asarray(v_glob_mean, dtype=np.float64).reshape(-1)
    if lg.shape != (n, 5) or not np.isfinite(lg).all():
        raise ValueError(f"Priority #1 expects finite cra_logits [N, 5], got {lg.shape}.")
    if v_mean.shape != (768,) or not np.isfinite(v_mean).all():
        raise ValueError(f"Priority #1 expects finite v_glob_mean [768], got {v_mean.shape}.")
    if p1_q_temp <= 0:
        raise ValueError(f"p1_q_temp must be > 0, got {p1_q_temp}.")

    # 1. Question-only CLIP-L temporal field + directional causal kernel
    e_q = clip_encoder.encode(list(questions))  # [N, 768]
    sim_q = np.einsum("ntd,nd->nt", v_norm, e_q)  # [N, T]
    f_q = zscore_rows(sim_q)
    _apply_causal_kernel_inplace(
        f_q,
        p_anc_by_idx,
        dir_by_idx,
        is_begin,
        is_end,
        u_time=u_time,
        use_continuous_time=use_continuous_time,
        sigma=sigma,
        sigma_u=sigma_u,
        sigma_0=sigma_0,
        lam_ord=lam_ord,
        boundary_guard=boundary_guard,
        allow_simul=False,
    )
    w_q = np.exp((f_q - f_q.max(axis=1, keepdims=True)) / float(p1_q_temp))
    w_q /= np.maximum(w_q.sum(axis=1, keepdims=True), 1e-12)

    # 2. Grounded CLIP-L answer similarity minus Train-only global video mean (PMI debiasing)
    a_flat = [str(answer_choices[i][j]) for i in range(n) for j in range(5)]
    e_a = clip_encoder.encode(a_flat).reshape(n, 5, 768)
    sim_a_all = np.einsum("ntd,ncd->ntc", v_norm, e_a)  # [N, T, 5]
    clip_a_pmi = (
        np.einsum("nt,ntc->nc", w_q, sim_a_all)
        - np.einsum("ncd,d->nc", e_a, v_mean)
    )

    # 3. Entropy-gated fusion with CRA logits
    p_cra = np.exp(lg - lg.max(axis=1, keepdims=True))
    p_cra /= np.maximum(p_cra.sum(axis=1, keepdims=True), 1e-12)
    ent_cra = -(p_cra * np.log(np.maximum(p_cra, 1e-12))).sum(axis=1) / np.log(5.0)
    comb = zscore_rows(lg) + (float(p1_weight) * ent_cra[:, None]) * zscore_rows(clip_a_pmi)
    return comb.argmax(axis=-1).astype(np.int64), comb


def compute_c_ev_from_field(dtc_field: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project [N, 32] field through locked 56-window bank and compute evidence concentration c_ev."""
    u_mat = np.asarray(dtc_field, dtype=np.float64) @ m2_mbr._FOOT.astype(np.float64).T
    fields_rec = u_mat @ m2_mbr._PINV.T
    z = (fields_rec - fields_rec.mean(axis=1, keepdims=True)) / np.maximum(
        fields_rec.std(axis=1, keepdims=True), 1e-9
    )
    q_z = np.exp(z - z.max(axis=1, keepdims=True))
    q_z /= np.maximum(q_z.sum(axis=1, keepdims=True), 1e-12)
    ent_z = -(q_z * np.log(np.maximum(q_z, 1e-12))).sum(axis=1) / np.log(float(m2_mbr.T))
    c_ev = np.clip(1.0 - ent_z, 0.0, 1.0)
    return c_ev, z


def compute_dtc_window_inside(
    *,
    video_frames: np.ndarray,
    m2_inside_6: np.ndarray,
    cra_answers: np.ndarray,
    questions: Sequence[str],
    answer_choices: Sequence[Sequence[str]],
    clip_encoder,
    timestamps: Optional[np.ndarray] = None,
    alpha_m2: float = 0.50,
    sigma: float = 6.0,
    sigma_u: float = DEFAULT_SIGMA_U,
    sigma_0: float = DEFAULT_SIGMA_0,
    lam_ord: float = 0.35,
    tau_anc: float = 0.05,
    boundary_guard: bool = True,
    use_continuous_time: bool = False,
    use_simul_where: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build [N, 56, 6] DTC window-inside scores (preserved for v1 backward compatibility)."""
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

    v_norm = v_raw / np.maximum(np.linalg.norm(v_raw, axis=-1, keepdims=True), 1e-8)
    u_time = normalize_timestamps(timestamps, n, m2_mbr.T) if use_continuous_time else None
    is_begin, is_end, _ = _boundary_flags_and_prior(questions)
    p_anc_by_idx, dir_by_idx = (
        _extract_anchor_distributions(
            v_norm, questions, clip_encoder,
            tau_anc=tau_anc,
            allow_simul=use_simul_where,
            legacy_two_word=(not use_continuous_time and not use_simul_where),
        )
        if lam_ord > 0.0
        else ({}, {})
    )

    qa_texts = [f"{questions[i]} {answer_choices[i][int(c_idx[i])]}" for i in range(n)]
    qa_embs = clip_encoder.encode(qa_texts)
    clip_qa_field = np.einsum("ntd,nd->nt", v_norm, qa_embs)

    m2_selected_u = u_m2[np.arange(n), :, 1 + c_idx]
    m2_field = m2_selected_u @ m2_mbr._PINV.T

    dual = zscore_rows(clip_qa_field)
    if alpha_m2 > 0.0:
        dual = dual + float(alpha_m2) * zscore_rows(m2_field)
    dtc_field = zscore_rows(dual)

    _apply_causal_kernel_inplace(
        dtc_field,
        p_anc_by_idx,
        dir_by_idx,
        is_begin,
        is_end,
        u_time=u_time,
        use_continuous_time=use_continuous_time,
        sigma=sigma,
        sigma_u=sigma_u,
        sigma_0=sigma_0,
        lam_ord=lam_ord,
        boundary_guard=boundary_guard,
        allow_simul=use_simul_where,
    )

    u_dtc_56 = dtc_field @ m2_mbr._FOOT.astype(np.float64).T
    u_dtc_6 = np.zeros((n, m2_mbr.N_BANK, 6), dtype=np.float64)
    u_dtc_6[np.arange(n), :, 1 + c_idx] = u_dtc_56
    return u_dtc_6, dtc_field


def compute_dtc_v2_probabilities(
    *,
    video_frames: np.ndarray,
    m2_inside_6: np.ndarray,
    cra_answers: np.ndarray,
    questions: Sequence[str],
    answer_choices: Sequence[Sequence[str]],
    clip_encoder,
    timestamps: Optional[np.ndarray] = None,
    cra_logits: Optional[np.ndarray] = None,
    v_glob_mean: Optional[np.ndarray] = None,
    alpha_m2: float = 0.50,
    sigma: float = 6.0,
    sigma_u: float = DEFAULT_SIGMA_U,
    sigma_0: float = DEFAULT_SIGMA_0,
    lam_ord: float = 0.35,
    tau_anc: float = 0.05,
    use_continuous_time: bool = True,
    use_simul_where: bool = True,
    boundary_guard: bool = True,
    p1_grounded_qa: bool = True,
    p1_weight: float = 1.0,
    p1_q_temp: float = 0.5,
    p2a_adaptive_beta: float = 0.50,
    p2a_med_c_ev: Optional[float] = None,
    p2a_std_c_ev: Optional[float] = None,
    p2a_max_beta: float = DEFAULT_P2A_MAX_BETA,
) -> Dict[str, object]:
    """End-to-end Q-Bound M2-DTC v2 + G-CTCK inference.

    Unsupervised BatchNorm-style calibration for P2a:
      - If `p2a_med_c_ev` and `p2a_std_c_ev` are provided, uses them read-only
        (used for Test evaluation with Val-calibrated stats).
      - If either is None, estimates (median(c_ev), std(c_ev)) unsupervised from
        the current split's c_ev distribution (used on Val; callers must cache
        and pass these stats read-only to Test so Test is never used to fit).

    Degenerates cleanly to DTC v1 when `p1_grounded_qa=False`,
    `boundary_guard=False`, `use_continuous_time=False`,
    `use_simul_where=False`, and `p2a_adaptive_beta=0.0`.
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

    v_norm = v_raw / np.maximum(np.linalg.norm(v_raw, axis=-1, keepdims=True), 1e-8)
    u_time = normalize_timestamps(timestamps, n, m2_mbr.T) if use_continuous_time else None
    is_begin, is_end, c4_prior = _boundary_flags_and_prior(questions)

    # Single anchor extraction pass: directional cues take precedence over simul,
    # so P1 (allow_simul=False) and WHERE (allow_simul=use_simul_where) share
    # the exact same anchor bank without encoding anchors twice.
    legacy_two_word = (not use_continuous_time) and (not use_simul_where)
    p_anc_by_idx, dir_by_idx = (
        _extract_anchor_distributions(
            v_norm,
            questions,
            clip_encoder,
            tau_anc=tau_anc,
            allow_simul=use_simul_where,
            legacy_two_word=legacy_two_word,
        )
        if lam_ord > 0.0
        else ({}, {})
    )

    # Priority #1 (WHAT): Grounded PMI-Debiased CLIP-L Uncertainty-Gated QA
    if p1_grounded_qa:
        if cra_logits is None:
            raise ValueError("DTC Priority #1 requires cra_logits [N, 5].")
        if v_glob_mean is None:
            raise ValueError("DTC Priority #1 requires Train-only v_glob_mean [768].")
        pred_answers, _ = compute_p1_grounded_answers(
            v_norm=v_norm,
            cra_logits=cra_logits,
            questions=questions,
            answer_choices=answer_choices,
            clip_encoder=clip_encoder,
            v_glob_mean=v_glob_mean,
            p_anc_by_idx=p_anc_by_idx,
            dir_by_idx=dir_by_idx,
            is_begin=is_begin,
            is_end=is_end,
            u_time=u_time,
            use_continuous_time=use_continuous_time,
            sigma=sigma,
            sigma_u=sigma_u,
            sigma_0=sigma_0,
            lam_ord=lam_ord,
            boundary_guard=boundary_guard,
            p1_weight=p1_weight,
            p1_q_temp=p1_q_temp,
        )
    else:
        pred_answers = c_idx.copy()

    # Dual-Space Fusion conditioned on pred_answers
    qa_texts = [f"{questions[i]} {answer_choices[i][int(pred_answers[i])]}" for i in range(n)]
    qa_embs = clip_encoder.encode(qa_texts)
    clip_qa_field = np.einsum("ntd,nd->nt", v_norm, qa_embs)

    m2_selected_u = u_m2[np.arange(n), :, 1 + pred_answers]
    m2_field = m2_selected_u @ m2_mbr._PINV.T

    dual = zscore_rows(clip_qa_field)
    if alpha_m2 > 0.0:
        dual = dual + float(alpha_m2) * zscore_rows(m2_field)
    dtc_field = zscore_rows(dual)

    # G-CTCK + Priority #3a (WHERE): 3-relation continuous-time causal kernel
    _apply_causal_kernel_inplace(
        dtc_field,
        p_anc_by_idx,
        dir_by_idx,
        is_begin,
        is_end,
        u_time=u_time,
        use_continuous_time=use_continuous_time,
        sigma=sigma,
        sigma_u=sigma_u,
        sigma_0=sigma_0,
        lam_ord=lam_ord,
        boundary_guard=boundary_guard,
        allow_simul=use_simul_where,
    )

    # Priority #2a (WHERE): Unsupervised-calibrated Evidence-Concentration Adaptive Beta
    c_ev, z = compute_c_ev_from_field(dtc_field)
    if p2a_med_c_ev is None or p2a_std_c_ev is None:
        med_c_ev = float(np.median(c_ev))
        std_c_ev = float(np.std(c_ev))
    else:
        med_c_ev = float(p2a_med_c_ev)
        std_c_ev = float(p2a_std_c_ev)

    cs = np.concatenate([np.zeros((n, 1), dtype=np.float64), np.cumsum(z, axis=1)], axis=1)
    t_g = (cs[:, m2_mbr._E] - cs[:, m2_mbr._S]) / np.sqrt(_SPAN_LEN)[None, :]

    if p2a_adaptive_beta > 0.0:
        beta = 1.0 + float(p2a_adaptive_beta) * np.maximum(0.0, c_ev - med_c_ev) / max(std_c_ev, 1e-6)
        beta = np.clip(beta, 1.0, float(p2a_max_beta))
        logits = beta[:, None] * t_g + c4_prior
    else:
        beta = np.ones(n, dtype=np.float64)
        logits = t_g + c4_prior

    p_dtc = m2_mbr.interval_probabilities(logits)
    return {
        "probabilities": p_dtc,
        "answers": pred_answers,
        "field": dtc_field,
        "c_ev": c_ev,
        "beta": beta,
        "c_ev_calib": (med_c_ev, std_c_ev),
    }
