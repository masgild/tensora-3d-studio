"""Anatomical facial soft-tissue deformation fields, nasolabial folds, and pose-space correctives.

Operates directly on a fitted GNM v4 character head mesh (or the canonical template)
to construct:
  1. Surface geodesic distance graphs with anatomical fissure barriers
     (oral fissure, palpebral eyelid fissure, nostril aperture, sagittal midline).
  2. Localized deformation fields for 11 anatomical facial muscles:
       - zygomaticus_major (L/R)
       - zygomaticus_minor (L/R)
       - levator_labii_superioris (L/R)
       - levator_labii_superioris_alaeque_nasi (L/R)
       - levator_anguli_oris (L/R)
       - risorius (L/R)
       - buccinator (L/R)
       - orbicularis_oculi (L/R)
       - orbicularis_oris (mid)
       - depressor_anguli_oris (L/R)
       - mentalis (mid)
  3. Anatomically curved nasolabial fold trajectories along the natural
     upper-lip / cheek fat-pad boundary, modeled through differential tissue
     displacement (raised cheek shoulder + taut medial lip + tapered fold
     boundary) rather than vertex engraving.
  4. Volume-preserving malar cheek fat-pad displacement with localized
     thin-plate / Laplacian soft-tissue regularization.
  5. Cheek-eyelid mechanical coupling with eyeball contact & eyelid thickness
     preservation and nonlinear corrective drivers.
  6. Nasal and upper-lip coupling (LLS + LLSAN) with rigid nasal-bridge and
     tip-cartilage preservation and smooth inner-nostril wall following.
  7. Residual Pose-Space Corrective (PSD) shape keys and Blender 4.3.2
     Simple-Expression nonlinear drivers for 7 key expression combinations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import linalg as sp_linalg
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

if __package__:
    from .runtime import HEAD
else:
    from runtime import HEAD


MUSCLE_NAMES: tuple[str, ...] = (
    "zygomaticus_major",
    "zygomaticus_minor",
    "levator_labii_superioris",
    "levator_labii_superioris_alaeque_nasi",
    "levator_anguli_oris",
    "risorius",
    "buccinator",
    "orbicularis_oculi",
    "orbicularis_oris",
    "depressor_anguli_oris",
    "mentalis",
)


@dataclass(frozen=True)
class PoseCorrectiveSpec:
    """Definition of one residual Pose-Space Corrective (PSD) shape key."""

    name: str
    family: str
    side: str  # "L", "R", or "mid"
    target_pose: dict[str, float]
    driver_expr: str
    arkit_inputs: tuple[str, ...]
    description: str


def _build_psd_specs() -> tuple[PoseCorrectiveSpec, ...]:
    specs: list[PoseCorrectiveSpec] = []
    for side, s_word, opp_word in (("L", "Left", "Right"), ("R", "Right", "Left")):
        ms = f"mouthSmile{s_word}"
        ms_opp = f"mouthSmile{opp_word}"
        cs = f"cheekSquint{s_word}"
        es = f"eyeSquint{s_word}"
        mu = f"mouthUpperUp{s_word}"
        ns = f"noseSneer{s_word}"

        # 1. Smile + cheek squint (+ eye squint coupling)
        specs.append(
            PoseCorrectiveSpec(
                name=f"PSD_SmileCheekSquint_{side}",
                family="smile_cheek_squint",
                side=side,
                target_pose={ms: 1.0, cs: 1.0},
                driver_expr=(
                    f"smoothstep(0.03,0.96,pow(clamp({ms}*max({cs},0.65*{es}),0.0,1.0),0.75))"
                ),
                arkit_inputs=(ms, cs, es),
                description="Duchenne smile + cheek/lower-eyelid soft-tissue coupling corrective",
            )
        )
        # 2. Smile + jaw open
        specs.append(
            PoseCorrectiveSpec(
                name=f"PSD_SmileJawOpen_{side}",
                family="smile_jaw_open",
                side=side,
                target_pose={ms: 1.0, "jawOpen": 1.0},
                driver_expr=f"smoothstep(0.04,0.96,pow(clamp({ms}*jawOpen,0.0,1.0),0.75))",
                arkit_inputs=(ms, "jawOpen"),
                description="Open-mouth smile commissure arc & cheek volume preservation corrective",
            )
        )
        # 3. Smile + upper-lip raise
        specs.append(
            PoseCorrectiveSpec(
                name=f"PSD_SmileUpperLipRaise_{side}",
                family="smile_upper_lip_raise",
                side=side,
                target_pose={ms: 1.0, mu: 1.0},
                driver_expr=f"smoothstep(0.04,0.96,pow(clamp({ms}*{mu},0.0,1.0),0.75))",
                arkit_inputs=(ms, mu),
                description="Broad toothy grin upper-lip arch & nasolabial shoulder corrective",
            )
        )
        # 4. Laughter + nasal compression
        specs.append(
            PoseCorrectiveSpec(
                name=f"PSD_LaughterNasalComp_{side}",
                family="laughter_nasal_compression",
                side=side,
                target_pose={ms: 1.0, "jawOpen": 0.65, cs: 0.85, ns: 0.70},
                driver_expr=(
                    f"smoothstep(0.04,0.95,pow(clamp({ms}*(0.55*{ns}+0.45*{cs})*(0.30+0.70*jawOpen),0.0,1.0),0.70))"
                ),
                arkit_inputs=(ms, ns, cs, "jawOpen"),
                description="Full laughter midface/paranasal compression & alar flare corrective",
            )
        )
        # 5. Sneer + upper-lip raise
        specs.append(
            PoseCorrectiveSpec(
                name=f"PSD_SneerUpperLipRaise_{side}",
                family="sneer_upper_lip_raise",
                side=side,
                target_pose={ns: 1.0, mu: 1.0},
                driver_expr=f"smoothstep(0.04,0.96,pow(clamp({ns}*{mu},0.0,1.0),0.75))",
                arkit_inputs=(ns, mu),
                description="LLSAN + LLS sneer nostril flare & paranasal compression corrective",
            )
        )
        # 7. Asymmetric smile + cheek elevation
        specs.append(
            PoseCorrectiveSpec(
                name=f"PSD_AsymSmirkCheek_{side}",
                family="asymmetric_smile_cheek",
                side=side,
                target_pose={ms: 1.0, cs: 0.85},
                driver_expr=(
                    f"smoothstep(0.04,0.95,clamp({ms}*(0.35+0.65*{cs})*(1.0-{ms_opp}),0.0,1.0))"
                ),
                arkit_inputs=(ms, cs, ms_opp),
                description="Unilateral smirk philtrum shift & asymmetric cheek elevation corrective",
            )
        )

    # 6. Frown + chin compression (bilateral midline)
    specs.append(
        PoseCorrectiveSpec(
            name="PSD_FrownChinComp",
            family="frown_chin_compression",
            side="mid",
            target_pose={
                "mouthFrownLeft": 1.0,
                "mouthFrownRight": 1.0,
                "mouthShrugLower": 1.0,
            },
            driver_expr=(
                "smoothstep(0.04,0.96,pow(clamp(0.5*(mouthFrownLeft+mouthFrownRight)"
                "*max(mouthShrugLower,0.5*(mouthPressLeft+mouthPressRight)),0.0,1.0),0.75))"
            ),
            arkit_inputs=(
                "mouthFrownLeft",
                "mouthFrownRight",
                "mouthShrugLower",
                "mouthPressLeft",
                "mouthPressRight",
            ),
            description="DAO frown + mentalis chin compression & labiomental sulcus corrective",
        )
    )
    return tuple(specs)


POSE_CORRECTIVE_SPECS: tuple[PoseCorrectiveSpec, ...] = _build_psd_specs()


@dataclass
class MuscleDeformationField:
    """Anatomical muscle deformation field on a character head mesh."""

    muscle_name: str
    channel_name: str
    side: str  # "L", "R", or "mid"
    origin_xyz: np.ndarray
    insertion_xyz: np.ndarray
    origin_mask: np.ndarray
    insertion_mask: np.ndarray
    contraction_dir: np.ndarray  # (N, 3) unit vectors along curved surface
    influence_mask: np.ndarray   # (N,) geodesic C2 mask in [0, 1]
    delta: np.ndarray            # (N, 3) regularized displacement in meters


@dataclass
class NasolabialTrajectory:
    """Character-adapted curved nasolabial fold trajectory and signed geodesic fields."""

    side: str
    control_points: np.ndarray   # (4, 3) cubic Bezier control points on character mesh
    curve_points: np.ndarray     # (M, 3) densely sampled curve on skin surface
    curve_tangents: np.ndarray   # (M, 3) unit tangents (ala -> mouth)
    signed_dist_m: np.ndarray    # (N,) signed geodesic distance (+ lateral cheek, - medial lip)
    arc_param: np.ndarray        # (N,) s in [0, 1] along fold (0 = ala, 1 = mouth taper)
    curvature_offset_m: float    # lateral bow deviation from straight chord (must be > 0)


@dataclass
class AnatomicalLandmarks:
    """Character-specific anatomical landmarks derived directly from mesh geometry."""

    mouth_center: np.ndarray
    mouth_corner_L: np.ndarray
    mouth_corner_R: np.ndarray
    upper_lip_top: np.ndarray
    lower_lip_bot: np.ndarray
    nose_tip: np.ndarray
    nose_bridge_top: np.ndarray
    ala_L: np.ndarray
    ala_R: np.ndarray
    eye_center_L: np.ndarray
    eye_center_R: np.ndarray
    inner_canthus_L: np.ndarray
    outer_canthus_L: np.ndarray
    inner_canthus_R: np.ndarray
    outer_canthus_R: np.ndarray
    lower_lid_mid_L: np.ndarray
    lower_lid_mid_R: np.ndarray
    malar_L: np.ndarray
    malar_R: np.ndarray
    zygoma_arch_L: np.ndarray
    zygoma_arch_R: np.ndarray
    chin_center: np.ndarray
    jaw_angle_L: np.ndarray
    jaw_angle_R: np.ndarray
    face_scale: float


# ---------------------------------------------------------------------------
# Basic math & mesh helpers
# ---------------------------------------------------------------------------

def _smoothstep_c2(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray:
    span = float(edge1 - edge0)
    if abs(span) < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    t = np.clip((np.asarray(x, dtype=np.float64) - edge0) / span, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _gauss(x: np.ndarray | float, center: float, sigma: float) -> np.ndarray:
    d = (np.asarray(x, dtype=np.float64) - center) / max(float(sigma), 1e-9)
    return np.exp(-0.5 * d * d)


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def compute_vertex_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    return _normalize(vn)


def _eyelid_rim_mask(tris: np.ndarray, skin: np.ndarray, sockets: np.ndarray) -> np.ndarray:
    sock_tri = sockets[tris].any(1)
    rim_verts = np.unique(tris[sock_tri])
    mask = np.zeros(len(skin), dtype=bool)
    mask[rim_verts] = True
    return mask & skin & (~sockets)


def extract_anatomical_landmarks(
    pos: np.ndarray,
    tris: np.ndarray,
    groups: dict[str, np.ndarray],
    joints: np.ndarray | None = None,
) -> AnatomicalLandmarks:
    """Extract character-specific anatomical landmarks directly from mesh geometry."""
    p = np.asarray(pos, dtype=np.float64)
    skin = groups["skin"]
    ext = groups.get("skin_exterior", skin) & skin
    ul = groups["upper_lip"] & skin
    ll = groups["lower_lip"] & skin
    lips = ul | ll
    nose = groups["nose_region"] & ext
    sockets = groups["eye_sockets"]
    rim = _eyelid_rim_mask(tris, skin, sockets)

    # Mouth corners & bounds
    lip_pts = p[lips]
    mouth_corner_L = lip_pts[int(np.argmax(lip_pts[:, 0]))].copy()
    mouth_corner_R = lip_pts[int(np.argmin(lip_pts[:, 0]))].copy()
    mouth_center = 0.5 * (mouth_corner_L + mouth_corner_R)
    mouth_center[2] = float(np.percentile(lip_pts[:, 2], 85))
    upper_lip_top = p[ul][int(np.argmax(p[ul, 1]))].copy()
    lower_lip_bot = p[ll][int(np.argmin(p[ll, 1]))].copy()

    # Nose landmarks
    nose_pts = p[nose]
    nose_tip = nose_pts[int(np.argmax(nose_pts[:, 2]))].copy()
    nose_bridge_top = nose_pts[int(np.argmax(nose_pts[:, 1]))].copy()

    # Alar creases: widest lateral-inferior points of nose_region
    y_ala_hi = nose_tip[1] + 0.008
    y_ala_lo = nose_tip[1] - 0.012
    ala_band = nose & (p[:, 1] >= y_ala_lo) & (p[:, 1] <= y_ala_hi) & (p[:, 2] > nose_tip[2] - 0.030)
    if not np.any(ala_band):
        ala_band = nose
    ala_pts = p[ala_band]
    ala_L = ala_pts[int(np.argmax(ala_pts[:, 0]))].copy()
    ala_R = ala_pts[int(np.argmin(ala_pts[:, 0]))].copy()

    # Eye centers & canthi
    def _eye_landmarks(side: str):
        orb = groups[f"{side}_orbital_region"] & skin
        side_rim = rim & orb
        if not np.any(side_rim):
            side_rim = orb & (~sockets)
        rpts = p[side_rim]
        if side == "left":
            inner = rpts[int(np.argmin(rpts[:, 0]))].copy()
            outer = rpts[int(np.argmax(rpts[:, 0]))].copy()
        else:
            inner = rpts[int(np.argmax(rpts[:, 0]))].copy()
            outer = rpts[int(np.argmin(rpts[:, 0]))].copy()
        mid_x = 0.5 * (inner[0] + outer[0])
        near_mid = rpts[np.abs(rpts[:, 0] - mid_x) < 0.006]
        if len(near_mid) == 0:
            near_mid = rpts
        lower_mid = near_mid[int(np.argmin(near_mid[:, 1]))].copy()
        if joints is not None and len(joints) >= 4:
            center = joints[2 if side == "left" else 3].astype(np.float64).copy()
        else:
            eye_g = groups.get(f"{side}_eye", side_rim)
            center = p[eye_g].mean(axis=0)
        return center, inner, outer, lower_mid

    eye_c_L, in_L, out_L, llid_L = _eye_landmarks("left")
    eye_c_R, in_R, out_R, llid_R = _eye_landmarks("right")

    # Malar prominence & zygomatic arch
    def _cheek_landmarks(side: str, sgn: float):
        infra = groups[f"{side}_infraorbital_region"] & ext
        zyg = groups[f"{side}_zygomatic_region"] & ext
        chk = groups[f"{side}_cheek_region"] & ext
        malar_pts = p[infra | (zyg & (sgn * p[:, 0] < sgn * (out_L[0] if sgn > 0 else out_R[0]) + 0.010))]
        malar = np.array([
            float(np.percentile(malar_pts[:, 0], 68 if sgn > 0 else 32)),
            float(np.percentile(malar_pts[:, 1], 55)),
            float(np.percentile(malar_pts[:, 2], 78)),
        ])
        zyg_pts = p[zyg]
        zyg_arch = np.array([
            float(np.percentile(zyg_pts[:, 0], 82 if sgn > 0 else 18)),
            float(np.percentile(zyg_pts[:, 1], 62)),
            float(np.percentile(zyg_pts[:, 2], 45)),
        ])
        chk_pts = p[chk]
        jaw_ang = np.array([
            float(np.percentile(chk_pts[:, 0], 85 if sgn > 0 else 15)),
            float(np.percentile(chk_pts[:, 1], 18)),
            float(np.percentile(chk_pts[:, 2], 35)),
        ])
        return malar, zyg_arch, jaw_ang

    malar_L, zyg_L, jaw_L = _cheek_landmarks("left", 1.0)
    malar_R, zyg_R, jaw_R = _cheek_landmarks("right", -1.0)

    chin_pts = p[groups["chin_region"] & ext]
    chin_center = np.array([
        0.0,
        float(np.percentile(chin_pts[:, 1], 45)),
        float(np.percentile(chin_pts[:, 2], 82)),
    ])

    ipd = float(np.linalg.norm(eye_c_L[:2] - eye_c_R[:2]))
    face_scale = float(np.clip(ipd / 0.0617, 0.80, 1.25))

    return AnatomicalLandmarks(
        mouth_center=mouth_center,
        mouth_corner_L=mouth_corner_L,
        mouth_corner_R=mouth_corner_R,
        upper_lip_top=upper_lip_top,
        lower_lip_bot=lower_lip_bot,
        nose_tip=nose_tip,
        nose_bridge_top=nose_bridge_top,
        ala_L=ala_L,
        ala_R=ala_R,
        eye_center_L=eye_c_L,
        eye_center_R=eye_c_R,
        inner_canthus_L=in_L,
        outer_canthus_L=out_L,
        inner_canthus_R=in_R,
        outer_canthus_R=out_R,
        lower_lid_mid_L=llid_L,
        lower_lid_mid_R=llid_R,
        malar_L=malar_L,
        malar_R=malar_R,
        zygoma_arch_L=zyg_L,
        zygoma_arch_R=zyg_R,
        chin_center=chin_center,
        jaw_angle_L=jaw_L,
        jaw_angle_R=jaw_R,
        face_scale=face_scale,
    )


# ---------------------------------------------------------------------------
# 1. Surface Geodesic Distance Graph with Anatomical Fissure Barriers
# ---------------------------------------------------------------------------

class SurfaceGeodesicSystem:
    """Fast surface-geodesic distance & localized thin-plate regularizer with fissure barriers.

    Prevents deformation and mask leakage across:
      - Mouth oral fissure (upper lip <-> lower lip across mouth_sock)
      - Palpebral eyelid fissure (upper lid <-> lower lid across eye_sockets)
      - Nostril aperture (lateral ala <-> inner nostril cavity / columella)
      - Sagittal midline (when solving unilateral L/R fields)
    """

    def __init__(
        self,
        pos: np.ndarray,
        tris: np.ndarray,
        groups: dict[str, np.ndarray],
        landmarks: AnatomicalLandmarks,
    ) -> None:
        self.pos = np.asarray(pos, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64)
        self.groups = groups
        self.landmarks = landmarks
        self.n_verts = len(self.pos)

        skin = groups["skin"]
        skin_ext = groups.get("skin_exterior", skin) & skin
        sockets = groups["eye_sockets"]
        mouth_sock = groups["mouth_sock"]

        # Nostril interior cavity vertices (~skin_exterior inside nasal box)
        nose_box = (
            (np.abs(self.pos[:, 0]) < 0.025)
            & (self.pos[:, 1] > landmarks.upper_lip_top[1] - 0.002)
            & (self.pos[:, 1] < landmarks.nose_bridge_top[1] - 0.005)
            & (self.pos[:, 2] > landmarks.nose_tip[2] - 0.045)
        )
        self.nostril_interior = skin & (~skin_ext) & nose_box
        self.exterior_skin = skin_ext & (~sockets) & (~mouth_sock) & (~self.nostril_interior)

        # Extract unique edges on exterior skin
        ext_tris = self.tris[self.exterior_skin[self.tris].all(1)]
        raw_edges = np.vstack([ext_tris[:, [0, 1]], ext_tris[:, [1, 2]], ext_tris[:, [2, 0]]])
        self.ext_edges = np.unique(np.sort(raw_edges, axis=1), axis=0)
        self.ext_edge_len = np.linalg.norm(
            self.pos[self.ext_edges[:, 0]] - self.pos[self.ext_edges[:, 1]], axis=1
        )

        # Pre-identify barrier edge categories
        a, b = self.ext_edges[:, 0], self.ext_edges[:, 1]
        ul = groups["upper_lip"]
        ll = groups["lower_lip"]
        ulr = groups["upper_lip_region"]
        llr = groups["lower_lip_region"]

        # Direct lip-fissure boundary edges between upper and lower lip
        self._lip_cross = (ul[a] & ll[b]) | (ll[a] & ul[b]) | (ulr[a] & llr[b]) | (llr[a] & ulr[b])

        # Direct eyelid-fissure crossing edges (upper lid <-> lower lid at canthal line)
        y_canth_L = 0.5 * (landmarks.inner_canthus_L[1] + landmarks.outer_canthus_L[1])
        y_canth_R = 0.5 * (landmarks.inner_canthus_R[1] + landmarks.outer_canthus_R[1])
        orb_L = groups["left_orbital_region"] & self.exterior_skin
        orb_R = groups["right_orbital_region"] & self.exterior_skin
        up_L = orb_L & (self.pos[:, 1] >= y_canth_L)
        lo_L = orb_L & (self.pos[:, 1] < y_canth_L)
        up_R = orb_R & (self.pos[:, 1] >= y_canth_R)
        lo_R = orb_R & (self.pos[:, 1] < y_canth_R)
        self._lid_cross = (up_L[a] & lo_L[b]) | (lo_L[a] & up_L[b]) | (up_R[a] & lo_R[b]) | (lo_R[a] & up_R[b])

        # Nostril-rim / septum crossing: keep lateral ala separated from midline columella/philtrum floor
        mid_sep = (np.abs(self.pos[:, 0]) < 0.0065) & (self.pos[:, 1] < landmarks.nose_tip[1] + 0.004) & (self.pos[:, 1] > landmarks.upper_lip_top[1] - 0.002)
        lat_ala = (np.abs(self.pos[:, 0]) >= 0.0065) & (np.abs(self.pos[:, 0]) < 0.025) & (self.pos[:, 1] < landmarks.nose_tip[1] + 0.008) & (self.pos[:, 1] > landmarks.upper_lip_top[1] - 0.002)
        self._nostril_cross = (mid_sep[a] & lat_ala[b]) | (lat_ala[a] & mid_sep[b])

        # Midline crossing edges
        self._midline_cross = (self.pos[a, 0] * self.pos[b, 0]) < -1e-9

        self._graph_cache: dict[tuple[bool, bool, bool, str], csr_matrix] = {}
        self._lap_cache: dict[tuple[bool, bool, bool], tuple[csr_matrix, csr_matrix]] = {}

    def get_graph(
        self,
        *,
        cut_lips: bool = False,
        cut_lids: bool = False,
        cut_nostril: bool = False,
        side: str = "both",
    ) -> csr_matrix:
        """Return sparse geodesic edge-length graph with requested anatomical barriers."""
        key = (bool(cut_lips), bool(cut_lids), bool(cut_nostril), str(side))
        cached = self._graph_cache.get(key)
        if cached is not None:
            return cached

        keep = np.ones(len(self.ext_edges), dtype=bool)
        if cut_lips:
            keep &= ~self._lip_cross
        if cut_lids:
            keep &= ~self._lid_cross
        if cut_nostril:
            keep &= ~self._nostril_cross
        if side == "L":
            keep &= (~self._midline_cross) & (self.pos[self.ext_edges[:, 0], 0] >= -0.001) & (self.pos[self.ext_edges[:, 1], 0] >= -0.001)
        elif side == "R":
            keep &= (~self._midline_cross) & (self.pos[self.ext_edges[:, 0], 0] <= 0.001) & (self.pos[self.ext_edges[:, 1], 0] <= 0.001)

        a = self.ext_edges[keep, 0]
        b = self.ext_edges[keep, 1]
        w = np.maximum(self.ext_edge_len[keep], 1e-6)
        rows = np.concatenate([a, b])
        cols = np.concatenate([b, a])
        vals = np.concatenate([w, w])
        g = coo_matrix((vals, (rows, cols)), shape=(self.n_verts, self.n_verts)).tocsr()
        self._graph_cache[key] = g
        return g

    def geodesic_distance(
        self,
        seed_indices: np.ndarray | Iterable[int],
        *,
        cut_lips: bool = False,
        cut_lids: bool = False,
        cut_nostril: bool = False,
        side: str = "both",
        limit: float = np.inf,
    ) -> np.ndarray:
        """Compute shortest-path geodesic distance (meters) from seed vertices along surface."""
        arr = np.asarray(seed_indices) if isinstance(seed_indices, np.ndarray) else np.asarray(list(seed_indices))
        if arr.dtype == bool:
            idx = np.flatnonzero(arr).astype(np.int64)
        else:
            idx = arr.astype(np.int64)
        if len(idx) == 0:
            return np.full(self.n_verts, np.inf, dtype=np.float64)
        g = self.get_graph(cut_lips=cut_lips, cut_lids=cut_lids, cut_nostril=cut_nostril, side=side)
        return dijkstra(g, directed=False, indices=idx, min_only=True, limit=limit)

    def geodesic_mask(
        self,
        seed_mask: np.ndarray,
        inner_radius: float,
        outer_radius: float,
        *,
        cut_lips: bool = False,
        cut_lids: bool = False,
        cut_nostril: bool = False,
        side: str = "both",
    ) -> np.ndarray:
        """Compute smooth C2 geodesic spatial influence mask in [0, 1]."""
        seeds = np.flatnonzero(seed_mask & self.exterior_skin)
        if len(seeds) == 0:
            return np.zeros(self.n_verts, dtype=np.float64)
        d = self.geodesic_distance(
            seeds,
            cut_lips=cut_lips,
            cut_lids=cut_lids,
            cut_nostril=cut_nostril,
            side=side,
            limit=outer_radius * 1.15,
        )
        m = 1.0 - _smoothstep_c2(inner_radius, outer_radius, np.where(np.isfinite(d), d, outer_radius + 1.0))
        m[~self.exterior_skin] = 0.0
        return m

    def _get_laplacian_pair(
        self,
        *,
        cut_lips: bool = False,
        cut_lids: bool = False,
        cut_nostril: bool = False,
    ) -> tuple[csr_matrix, csr_matrix]:
        key = (bool(cut_lips), bool(cut_lids), bool(cut_nostril))
        cached = self._lap_cache.get(key)
        if cached is not None:
            return cached
        keep = np.ones(len(self.ext_edges), dtype=bool)
        if cut_lips:
            keep &= ~self._lip_cross
        if cut_lids:
            keep &= ~self._lid_cross
        if cut_nostril:
            keep &= ~self._nostril_cross
        a = self.ext_edges[keep, 0]
        b = self.ext_edges[keep, 1]
        w = 1.0 / np.clip(self.ext_edge_len[keep], 0.0005, 0.008)
        adj = coo_matrix((w, (a, b)), shape=(self.n_verts, self.n_verts)).tocsr()
        adj = adj + adj.T
        deg = adj.sum(axis=1).A1
        L = diags(deg) - adj
        inv_deg = np.where(deg > 1e-8, 1.0 / np.maximum(deg, 1e-8), 0.0)
        Ln = diags(inv_deg) @ L
        B = (Ln.T @ Ln).tocsr()
        self._lap_cache[key] = (L.tocsr(), B)
        return L, B

    def regularize_displacement(
        self,
        raw_delta: np.ndarray,
        active_mask: np.ndarray,
        pin_weight: np.ndarray,
        *,
        bend_weight: float = 1.8,
        membrane_weight: float = 0.06,
        cut_lips: bool = False,
        cut_lids: bool = False,
        cut_nostril: bool = False,
        hard_zero_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Localized thin-plate (biharmonic + membrane) soft-tissue regularization on active patch.

        Distributes displacement smoothly across the facial surface without sharp
        creases, triangular pinching, or cross-fissure leakage, while pinning
        outside the active domain strictly to zero to preserve facial identity.
        """
        live = np.asarray(active_mask, dtype=bool) & self.exterior_skin
        if hard_zero_mask is not None:
            live = live & (~np.asarray(hard_zero_mask, dtype=bool))
        idx_live = np.flatnonzero(live)
        if len(idx_live) < 4:
            return np.zeros_like(raw_delta, dtype=np.float64)

        L, B = self._get_laplacian_pair(
            cut_lips=cut_lips, cut_lids=cut_lids, cut_nostril=cut_nostril
        )
        # Scale operator to O(1) diagonal so weights are scale-invariant across meshes
        L_sub = L[idx_live][:, idx_live]
        B_sub = B[idx_live][:, idx_live]
        med_L = max(float(np.median(L_sub.diagonal())), 1e-6)
        med_B = max(float(np.median(B_sub.diagonal())), 1e-6)

        pw = np.maximum(np.asarray(pin_weight, dtype=np.float64)[idx_live], 0.0)
        sys_mat = (
            (bend_weight / med_B) * B_sub
            + (membrane_weight / med_L) * L_sub
            + diags(pw + 1e-4)
        ).tocsc()

        out = np.zeros_like(raw_delta, dtype=np.float64)
        rhs_all = (pw[:, None]) * raw_delta[idx_live]
        for k in range(3):
            out[idx_live, k] = spsolve(sys_mat, rhs_all[:, k])
        return out


# ---------------------------------------------------------------------------
# 2. Curved Anatomical Nasolabial Fold Trajectory & Differential Tissue Model
# ---------------------------------------------------------------------------

def extract_nasolabial_trajectory(
    geo: SurfaceGeodesicSystem,
    side: str,
) -> NasolabialTrajectory:
    """Construct an anatomically curved nasolabial fold along the upper-lip / cheek boundary.

    Traces a smooth cubic Bezier curve on the character's exterior skin from
    the lateral nasal ala-cheek crease, bowing convexly outward along the
    natural boundary between `upper_lip_region` and `infraorbital/cheek`, and
    tapering gently inferolaterally beside the oral commissure.
    """
    sgn = 1.0 if side == "L" else -1.0
    lm = geo.landmarks
    pos = geo.pos
    g = geo.groups
    ext = geo.exterior_skin

    ala = lm.ala_L if side == "L" else lm.ala_R
    corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
    side_word = "left" if side == "L" else "right"

    # Locate the actual mesh boundary between upper_lip_region and cheek/infraorbital
    ulr = g["upper_lip_region"] & ext
    chk = (g[f"{side_word}_infraorbital_region"] | g[f"{side_word}_cheek_region"]) & ext
    a, b = geo.ext_edges[:, 0], geo.ext_edges[:, 1]
    bnd_e = (ulr[a] & chk[b]) | (chk[a] & ulr[b])
    bnd_v = np.unique(np.concatenate([a[bnd_e], b[bnd_e]]))
    bnd_v = bnd_v[(sgn * pos[bnd_v, 0]) > 0.008]

    # Control points anchored to character anatomy along the natural upper-lip / cheek boundary:
    # P0: alar-facial crease (tucked snugly inside lateral nostril wing groove)
    p0 = ala.copy()
    p0[0] = sgn * (abs(ala[0]) - 0.0005 * lm.face_scale)
    p0[1] = ala[1] - 0.0014 * lm.face_scale

    # P3: anatomical parenthesis taper beside the oral commissure (steeply downward, never horizontal)
    p3 = corner.copy()
    p3[0] = sgn * (abs(corner[0]) + 0.0040 * lm.face_scale)
    p3[1] = corner[1] - 0.0042 * lm.face_scale

    # Steep, natural parenthesis (  ) curve (~60 deg below horizontal right from the alar base)
    # hugging the alar-labial boundary with ~2.3-2.6 mm gentle convex bow (never handlebar, never straight!)
    y_hi = p0[1] - 0.36 * (p0[1] - p3[1])
    y_lo = p0[1] - 0.70 * (p0[1] - p3[1])
    x0_abs, x3_abs = abs(p0[0]), abs(p3[0])
    x_p1_nat = x0_abs + 0.32 * (x3_abs - x0_abs) + 0.0021 * lm.face_scale
    x_p2_nat = x0_abs + 0.70 * (x3_abs - x0_abs) + 0.0023 * lm.face_scale
    if len(bnd_v) >= 6:
        bpts = pos[bnd_v]
        hi_sel = bpts[np.abs(bpts[:, 1] - y_hi) < 0.005]
        lo_sel = bpts[np.abs(bpts[:, 1] - y_lo) < 0.005]
        x_p1_b = float(np.median(np.abs(hi_sel[:, 0]))) if len(hi_sel) else x_p1_nat
        x_p2_b = float(np.median(np.abs(lo_sel[:, 0]))) if len(lo_sel) else x_p2_nat
        x_p1 = float(np.clip(0.25 * x_p1_b + 0.75 * x_p1_nat, x0_abs + 0.0016 * lm.face_scale, x3_abs - 0.0018 * lm.face_scale))
        x_p2 = float(np.clip(0.25 * x_p2_b + 0.75 * x_p2_nat, x_p1 + 0.0014 * lm.face_scale, x3_abs + 0.0010 * lm.face_scale))
    else:
        x_p1, x_p2 = x_p1_nat, x_p2_nat

    p1 = np.array([sgn * x_p1, y_hi, 0.66 * p0[2] + 0.34 * p3[2]], dtype=np.float64)
    p2 = np.array([sgn * x_p2, y_lo, 0.34 * p0[2] + 0.66 * p3[2]], dtype=np.float64)

    # Project control points onto exterior skin surface
    ext_idx = np.flatnonzero(ext & (sgn * pos[:, 0] > 0.004))
    ext_tree = cKDTree(pos[ext_idx])
    ctrl_raw = np.vstack([p0, p1, p2, p3])
    _, nn = ext_tree.query(ctrl_raw)
    ctrl_pts = pos[ext_idx[nn]]

    # Sample smooth cubic Bezier & snap to skin surface
    ts = np.linspace(0.0, 1.0, 41)
    omt = 1.0 - ts
    bez = (
        (omt ** 3)[:, None] * ctrl_pts[0]
        + (3.0 * (omt ** 2) * ts)[:, None] * ctrl_pts[1]
        + (3.0 * omt * (ts ** 2))[:, None] * ctrl_pts[2]
        + (ts ** 3)[:, None] * ctrl_pts[3]
    )
    _, nn_c = ext_tree.query(bez)
    # Blend Bezier with snapped surface for sub-vertex smoothness along face contour
    curve_pts = 0.65 * bez + 0.35 * pos[ext_idx[nn_c]]

    tangents = np.gradient(curve_pts, axis=0)
    tangents = _normalize(tangents)

    # Measure curvature offset from straight chord P0->P3
    chord = curve_pts[-1] - curve_pts[0]
    chord_u = chord / max(float(np.linalg.norm(chord)), 1e-9)
    rel = curve_pts - curve_pts[0]
    perp = rel - np.einsum("ij,j->i", rel, chord_u)[:, None] * chord_u[None, :]
    curvature_offset_m = float(np.max(np.linalg.norm(perp, axis=1)))

    # Compute geodesic distance from curve vertices along exterior skin (lip-cut)
    curve_seed_verts = np.unique(ext_idx[nn_c])
    geo_d = geo.geodesic_distance(
        curve_seed_verts,
        cut_lips=True,
        cut_lids=True,
        cut_nostril=True,
        side=side,
        limit=0.055 * lm.face_scale,
    )

    # Determine nearest arc-length parameter s in [0, 1] and lateral/medial sign
    curve_tree = cKDTree(curve_pts)
    _, best_c = curve_tree.query(pos)
    seg_lens = np.linalg.norm(np.diff(curve_pts, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    cum_s /= max(float(cum_s[-1]), 1e-9)
    arc_param = cum_s[best_c]

    # Lateral cheek is +sgn in X relative to the curve point; refine via surface normal x tangent
    vnorm = compute_vertex_normals(pos, geo.tris)
    nearest_p = curve_pts[best_c]
    nearest_t = tangents[best_c]
    # Tangent goes from ala (top-medial) downward toward lateral mouth:
    # For Left (+X): tangent ~ (+0.35, -0.94, 0), normal ~ (+0.2, 0, +0.98)
    # cross(normal, tangent) points roughly (+X, +Y, 0) = lateral/superior cheek side!
    lat_vec = _normalize(np.cross(vnorm, nearest_t))
    # Ensure lat_vec points laterally (+sgn * X)
    flip = np.where(lat_vec[:, 0] * sgn < 0.0, -1.0, 1.0)
    lat_vec *= flip[:, None]
    sign_side = np.where(np.einsum("ij,ij->i", pos - nearest_p, lat_vec) >= 0.0, 1.0, -1.0)
    signed_dist = np.where(np.isfinite(geo_d), sign_side * geo_d, sign_side * 0.060)

    return NasolabialTrajectory(
        side=side,
        control_points=ctrl_pts,
        curve_points=curve_pts,
        curve_tangents=tangents,
        signed_dist_m=signed_dist,
        arc_param=arc_param,
        curvature_offset_m=curvature_offset_m,
    )


# ---------------------------------------------------------------------------
# 3. Volume-Preserving Soft-Tissue Bulge & Eyeball/Nostril Constraints
# ---------------------------------------------------------------------------

def compute_tangential_compression_per_vertex(
    pos_rest: np.ndarray,
    delta: np.ndarray,
    tris: np.ndarray,
) -> np.ndarray:
    """Compute per-vertex tangential compression c = max(0, 1 - lambda_min) via triangle SVD."""
    v0 = pos_rest
    v1 = pos_rest + delta
    p0, p1, p2 = v0[tris[:, 0]], v0[tris[:, 1]], v0[tris[:, 2]]
    q0, q1, q2 = v1[tris[:, 0]], v1[tris[:, 1]], v1[tris[:, 2]]

    d1, d2 = p1 - p0, p2 - p0
    n_raw = np.cross(d1, d2)
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    n_tri = n_raw / np.maximum(n_len, 1e-14)
    e1 = d1 / np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-14)
    e2 = _normalize(np.cross(n_tri, e1))

    dm = np.empty((len(tris), 2, 2), dtype=np.float64)
    dm[:, 0, 0] = np.einsum("ij,ij->i", d1, e1)
    dm[:, 0, 1] = np.einsum("ij,ij->i", d2, e1)
    dm[:, 1, 0] = np.einsum("ij,ij->i", d1, e2)
    dm[:, 1, 1] = np.einsum("ij,ij->i", d2, e2)

    dp1, dp2 = q1 - q0, q2 - q0
    np_raw = np.cross(dp1, dp2)
    np_len = np.linalg.norm(np_raw, axis=1, keepdims=True)
    np_tri = np_raw / np.maximum(np_len, 1e-14)
    ep1 = dp1 / np.maximum(np.linalg.norm(dp1, axis=1, keepdims=True), 1e-14)
    ep2 = _normalize(np.cross(np_tri, ep1))

    ds = np.empty((len(tris), 2, 2), dtype=np.float64)
    ds[:, 0, 0] = np.einsum("ij,ij->i", dp1, ep1)
    ds[:, 0, 1] = np.einsum("ij,ij->i", dp2, ep1)
    ds[:, 1, 0] = np.einsum("ij,ij->i", dp1, ep2)
    ds[:, 1, 1] = np.einsum("ij,ij->i", dp2, ep2)

    det_dm = dm[:, 0, 0] * dm[:, 1, 1] - dm[:, 0, 1] * dm[:, 1, 0]
    valid = (np.abs(det_dm) > 1e-14) & (n_len[:, 0] > 1e-14) & (np_len[:, 0] > 1e-14)

    # Analytical 2x2 singular values of F = ds @ inv(dm) (much faster than np.linalg.svd)
    c_tri = np.zeros(len(tris), dtype=np.float64)
    if np.any(valid):
        inv_d = 1.0 / det_dm[valid]
        a00 = dm[valid, 1, 1] * inv_d
        a01 = -dm[valid, 0, 1] * inv_d
        a10 = -dm[valid, 1, 0] * inv_d
        a11 = dm[valid, 0, 0] * inv_d
        f00 = ds[valid, 0, 0] * a00 + ds[valid, 0, 1] * a10
        f01 = ds[valid, 0, 0] * a01 + ds[valid, 0, 1] * a11
        f10 = ds[valid, 1, 0] * a00 + ds[valid, 1, 1] * a10
        f11 = ds[valid, 1, 0] * a01 + ds[valid, 1, 1] * a11
        # C = F^T F eigenvalues -> sigma_min = sqrt(lambda_min(C))
        c00 = f00 * f00 + f10 * f10
        c01 = f00 * f01 + f10 * f11
        c11 = f01 * f01 + f11 * f11
        tr = c00 + c11
        disc = np.sqrt(np.maximum((c00 - c11) ** 2 + 4.0 * c01 * c01, 0.0))
        lam_min = np.sqrt(np.maximum(0.5 * (tr - disc), 0.0))
        c_tri[valid] = np.maximum(0.0, 1.0 - lam_min)

    area = 0.5 * n_len[:, 0]
    v_acc = np.zeros(len(pos_rest), dtype=np.float64)
    v_w = np.zeros(len(pos_rest), dtype=np.float64)
    for k in range(3):
        np.add.at(v_acc, tris[:, k], c_tri * area)
        np.add.at(v_w, tris[:, k], area)
    return v_acc / np.maximum(v_w, 1e-14)


def _closest_points_on_triangles(
    pts: np.ndarray,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
    tri_normals: np.ndarray,
    tree: cKDTree,
    k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closest points and outward unit normals on a triangle mesh."""
    _, cand = tree.query(pts, k=min(k, len(tri_a)))
    if cand.ndim == 1:
        cand = cand[:, None]
    p = pts[:, None, :]
    a, b, c = tri_a[cand], tri_b[cand], tri_c[cand]
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("nkj,nkj->nk", ab, ap)
    d2 = np.einsum("nkj,nkj->nk", ac, ap)
    d3 = np.einsum("nkj,nkj->nk", ab, p - b)
    d4 = np.einsum("nkj,nkj->nk", ac, p - b)
    d5 = np.einsum("nkj,nkj->nk", ab, p - c)
    d6 = np.einsum("nkj,nkj->nk", ac, p - c)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    safe = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    vf = vb / safe
    wf = vc / safe
    uf = 1.0 - vf - wf
    cp = a * uf[..., None] + b * vf[..., None] + c * wf[..., None]

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    cp = np.where(m_a[..., None], a, cp)
    m_b = (d3 >= 0.0) & (d4 <= d3)
    cp = np.where(m_b[..., None], b, cp)
    m_c = (d6 >= 0.0) & (d5 <= d6)
    cp = np.where(m_c[..., None], c, cp)
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~m_a) & (~m_b)
    v_ab = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-18, d1 - d3, 1.0), 0.0, 1.0)
    cp = np.where(m_ab[..., None], a + v_ab[..., None] * ab, cp)
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~m_a) & (~m_c)
    w_ac = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-18, d2 - d6, 1.0), 0.0, 1.0)
    cp = np.where(m_ac[..., None], a + w_ac[..., None] * ac, cp)
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & (~m_b) & (~m_c)
    num_bc = d4 - d3
    den_bc = (d4 - d3) + (d5 - d6)
    w_bc = np.clip(num_bc / np.where(np.abs(den_bc) > 1e-18, den_bc, 1.0), 0.0, 1.0)
    cp = np.where(m_bc[..., None], b + w_bc[..., None] * (c - b), cp)

    dist2 = np.sum((p - cp) ** 2, axis=-1)
    best = np.argmin(dist2, axis=1)
    row = np.arange(len(pts))
    return cp[row, best], tri_normals[cand[row, best]]


def _spherical_eyelid_elevation(
    pos: np.ndarray,
    eye_center: np.ndarray,
    weight: np.ndarray,
    angle_rad: float,
    lateral_gather: float = 0.0,
    sgn: float = 1.0,
) -> np.ndarray:
    """Slide eyelid skin tangentially along the spherical eyeball surface around `eye_center`.

    Positive `angle_rad` rotates the lower eyelid UPWARD (+Y) while hugging the eyeball's
    exact radius (0.0 mm anterior detachment and 0.0 mm corneal penetration!).
    """
    r = pos - eye_center[None, :]
    theta = angle_rad * weight
    c = np.cos(theta)
    s = np.sin(theta)
    ry = r[:, 1]
    rz = r[:, 2]
    new_y = ry * c + rz * s
    new_z = -ry * s + rz * c
    delta = np.zeros_like(pos)
    delta[:, 1] = new_y - ry
    delta[:, 2] = new_z - rz
    if abs(lateral_gather) > 1e-9:
        phi = -sgn * lateral_gather * weight
        cp, sp = np.cos(phi), np.sin(phi)
        rx = r[:, 0]
        rz2 = new_z
        delta[:, 0] = (rx * cp + rz2 * sp) - rx
        delta[:, 2] = (-rx * sp + rz2 * cp) - rz
    return delta


def enforce_eyelid_contact_and_thickness(
    delta: np.ndarray,
    pos: np.ndarray,
    tris: np.ndarray,
    groups: dict[str, np.ndarray],
    side: str,
    *,
    min_clearance: float = 0.00028,
    max_detach_mm: float = 0.35,
) -> np.ndarray:
    """Keep exterior eyelid skin strictly conforming to the eyeball (zero duck-bill, zero clipping).

    NEVER pushes `eye_sockets` interior lining vertices outward in front of the globe!
    Only enforces clearance and contact on exterior orbital skin vertices starting outside the cornea.
    """
    out = delta.copy()
    side_word = "left" if side == "L" else "right"
    skin = groups["skin"]
    skin_ext = groups.get("skin_exterior", skin) & skin
    sockets = groups["eye_sockets"]
    orb_mask = skin_ext & (~sockets) & groups[f"{side_word}_orbital_region"]
    idx_lid = np.flatnonzero(orb_mask)
    if len(idx_lid) == 0:
        return out

    cornea_mask = groups["eye_exteriors"] & groups[f"{side_word}_eye"]
    cornea_tris = tris[cornea_mask[tris].all(1)]
    if len(cornea_tris) == 0:
        return out
    tri_a, tri_b, tri_c = pos[cornea_tris[:, 0]], pos[cornea_tris[:, 1]], pos[cornea_tris[:, 2]]
    fn = _normalize(np.cross(tri_b - tri_a, tri_c - tri_a))
    tree = cKDTree((tri_a + tri_b + tri_c) / 3.0)

    rest_pts = pos[idx_lid]
    closest0, n0 = _closest_points_on_triangles(rest_pts, tri_a, tri_b, tri_c, fn, tree)
    signed0 = np.einsum("ij,ij->i", rest_pts - closest0, n0)

    rim_mask_all = _eyelid_rim_mask(tris, skin, sockets)
    is_rim = rim_mask_all[idx_lid] | (signed0 < 0.0026)
    moving = np.linalg.norm(out[idx_lid], axis=1) > 1e-5

    # Step A: pull back any anterior lid-margin detachment onto eyeball contour (+ rest thickness)
    deformed_1 = rest_pts + out[idx_lid]
    cp1, n1 = _closest_points_on_triangles(deformed_1, tri_a, tri_b, tri_c, fn, tree)
    signed1 = np.einsum("ij,ij->i", deformed_1 - cp1, n1)
    max_allowed = np.maximum(signed0, 0.00025) + max_detach_mm * 0.001
    excess = signed1 - max_allowed
    pull_mask = is_rim & moving & (signed0 >= 0.0) & (excess > 0.0)
    if np.any(pull_mask):
        out[idx_lid[pull_mask]] -= n1[pull_mask] * (0.95 * excess[pull_mask, None])

    # Step B: strict non-penetration across t in [0.1, 1.0] ONLY for vertices starting outside cornea
    outside_rest = signed0 >= 0.00005
    floor_per_v = np.where(outside_rest, np.maximum(np.minimum(signed0, min_clearance) * 0.85, 0.00012), -1.0)
    alphas = np.linspace(0.10, 1.0, 19)
    total_push = np.zeros((len(idx_lid), 3), dtype=np.float64)
    for _ in range(5):
        worst_push = np.zeros((len(idx_lid), 3), dtype=np.float64)
        worst_mag = np.zeros(len(idx_lid), dtype=np.float64)
        any_fix = False
        for t in alphas:
            deformed = rest_pts + t * (out[idx_lid] + total_push)
            cp, nrm = _closest_points_on_triangles(deformed, tri_a, tri_b, tri_c, fn, tree)
            signed = np.einsum("ij,ij->i", deformed - cp, nrm)
            deficit = (floor_per_v + 3.5e-5) - signed
            fix = outside_rest & moving & (deficit > 0.0)
            if np.any(fix):
                any_fix = True
                mag = np.minimum(deficit[fix] / t, 0.0025)
                better = mag > worst_mag[fix]
                idx_fix = np.flatnonzero(fix)[better]
                worst_mag[idx_fix] = mag[better]
                worst_push[idx_fix] = nrm[fix][better] * mag[better, None]
        if not any_fix:
            break
        total_push += worst_push
        norms = np.linalg.norm(total_push, axis=1, keepdims=True)
        total_push = np.where(norms > 0.0028, total_push * (0.0028 / np.maximum(norms, 1e-12)), total_push)

    out[idx_lid] += total_push
    return out


def enforce_dental_arch_clearance(
    delta: np.ndarray,
    pos: np.ndarray,
    tris: np.ndarray,
    groups: dict[str, np.ndarray],
    *,
    min_clearance: float = 0.0012,
    side: str = "both",
) -> np.ndarray:
    """Prevent upper-lip & oral skin from ever clipping posteriorly into rigid upper teeth & gums.

    Computes exact closest-point signed clearance against anterior faces of `upper_teeth_and_gums`
    (and `teeth`) across t in [0.4, 1.0], smoothly pushing any encroaching lip vertices forward
    along +Z / outward dental-arch normal so gums & canine crowns NEVER poke through the upper lip!
    """
    if "upper_teeth_and_gums" not in groups:
        return delta
    out = delta.copy()
    skin = groups["skin"]
    skin_ext = groups.get("skin_exterior", skin) & skin
    lip_mask = skin_ext & (
        groups["upper_lip"]
        | groups["upper_lip_region"]
        | groups["lower_lip"]
    )
    if side == "L":
        lip_mask &= pos[:, 0] > -0.006
    elif side == "R":
        lip_mask &= pos[:, 0] < 0.006
    idx_lip = np.flatnonzero(lip_mask)
    if len(idx_lip) == 0:
        return out

    dental_mask = groups["upper_teeth_and_gums"]
    dental_tris = tris[dental_mask[tris].all(1)]
    if len(dental_tris) == 0:
        return out
    tri_a, tri_b, tri_c = pos[dental_tris[:, 0]], pos[dental_tris[:, 1]], pos[dental_tris[:, 2]]
    fn = _normalize(np.cross(tri_b - tri_a, tri_c - tri_a))
    # Keep anterior/buccal faces pointing forward/outward (+Z or outward X)
    ant_keep = (fn[:, 2] > -0.05)
    if np.count_nonzero(ant_keep) >= 16:
        tri_a, tri_b, tri_c, fn = tri_a[ant_keep], tri_b[ant_keep], tri_c[ant_keep], fn[ant_keep]
    tree = cKDTree((tri_a + tri_b + tri_c) / 3.0)

    # Also build an XY-cylinder anterior Z envelope from the upper dental arch vertices
    d_verts = pos[dental_mask]
    d_xy_tree = cKDTree(d_verts[:, :2])

    rest_pts = pos[idx_lip]
    moving = np.linalg.norm(out[idx_lip], axis=1) > 1e-5
    if not np.any(moving):
        return out

    # Ensure clearance floor respects each vertex's rest thickness (never pushes rest lip outward!)
    cp0, n0 = _closest_points_on_triangles(rest_pts, tri_a, tri_b, tri_c, fn, tree)
    signed0 = np.einsum("ij,ij->i", rest_pts - cp0, n0)
    floor_v = np.minimum(np.maximum(signed0 * 0.78, 0.0009), min_clearance)

    total_push = np.zeros((len(idx_lip), 3), dtype=np.float64)
    for _ in range(4):
        worst_push = np.zeros((len(idx_lip), 3), dtype=np.float64)
        worst_mag = np.zeros(len(idx_lip), dtype=np.float64)
        any_fix = False
        for t in (0.5, 0.75, 1.0):
            deformed = rest_pts + t * (out[idx_lip] + total_push)
            # Check XY proximity to upper dental arch so we only constrain vertices overlapping teeth/gums
            d_xy, nn_xy = d_xy_tree.query(deformed[:, :2], k=min(8, len(d_verts)))
            if nn_xy.ndim == 1:
                d_xy, nn_xy = d_xy[:, None], nn_xy[:, None]
            over_teeth = d_xy[:, 0] < 0.0045
            max_dental_z = np.max(d_verts[nn_xy, 2], axis=1)
            # Require deformed Z >= max_dental_z + floor_v whenever vertex overlaps dental arch in XY
            z_deficit = (max_dental_z + floor_v) - deformed[:, 2]
            fix = moving & over_teeth & (z_deficit > 0.0)
            if np.any(fix):
                any_fix = True
                mag = np.minimum(z_deficit[fix] / t, 0.009)
                better = mag > worst_mag[fix]
                idx_fix = np.flatnonzero(fix)[better]
                worst_mag[idx_fix] = mag[better]
                # Push cleanly forward along +Z (and gently outward radially along dental arch normal)
                push_dir = np.zeros((len(idx_fix), 3), dtype=np.float64)
                push_dir[:, 2] = 0.94
                push_dir[:, 0] = 0.25 * np.sign(deformed[idx_fix, 0]) * _smoothstep_c2(0.008, 0.022, np.abs(deformed[idx_fix, 0]))
                push_dir = _normalize(push_dir)
                worst_push[idx_fix] = push_dir * mag[better, None]
        if not any_fix:
            break
        total_push += worst_push

    # Smooth total_push gently across neighboring lip vertices so clearance never leaves a sharp bump
    if np.any(total_push != 0.0):
        lip_tree = cKDTree(rest_pts)
        d_nbr, idx_nbr = lip_tree.query(rest_pts, k=min(8, len(rest_pts)))
        w_nbr = np.exp(-0.5 * (d_nbr / 0.0045) ** 2)
        w_nbr /= np.maximum(w_nbr.sum(axis=1, keepdims=True), 1e-12)
        smoothed = np.einsum("nk,nkj->nj", w_nbr, total_push[idx_nbr])
        # Keep maximum of smoothed and raw along +Z so hard non-penetration never loosens
        total_push[:, 2] = np.maximum(total_push[:, 2], smoothed[:, 2])
        total_push[:, 0] = smoothed[:, 0]
        total_push[:, 1] = smoothed[:, 1]
        out[idx_lip] += total_push
    return out


def transfer_interior_surfaces(
    delta: np.ndarray,
    geo: SurfaceGeodesicSystem,
    *,
    side: str = "both",
) -> np.ndarray:
    """Smoothly follow exterior skin motion on inner nostril walls and eye_sockets lining.

    For `eye_sockets`, strictly clamps anterior (+Z) extrusion so the inner conjunctival lining
    NEVER pokes out in front of the exterior eyelid margin!
    """
    out = delta.copy()
    pos = geo.pos
    g = geo.groups
    ext = geo.exterior_skin

    nostril_int = geo.nostril_interior.copy()
    if side == "L":
        nostril_int &= pos[:, 0] > 0.002
    elif side == "R":
        nostril_int &= pos[:, 0] < -0.002
    if np.any(nostril_int):
        ext_nose = ext & g["nose_region"]
        if side == "L":
            ext_nose &= pos[:, 0] > 0.002
        elif side == "R":
            ext_nose &= pos[:, 0] < -0.002
        if np.any(ext_nose):
            ext_idx = np.flatnonzero(ext_nose)
            tree = cKDTree(pos[ext_idx])
            int_idx = np.flatnonzero(nostril_int)
            d, nn = tree.query(pos[int_idx], k=min(6, len(ext_idx)))
            if nn.ndim == 1:
                d, nn = d[:, None], nn[:, None]
            w = np.exp(-0.5 * (d / 0.004) ** 2)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            fade = 1.0 - _smoothstep_c2(0.002, 0.012, d[:, 0])
            out[int_idx] = (w[:, :, None] * out[ext_idx[nn]]).sum(axis=1) * fade[:, None]

    sockets = g["eye_sockets"] & g["skin"]
    if side == "L":
        sockets &= pos[:, 0] > 0.005
    elif side == "R":
        sockets &= pos[:, 0] < -0.005
    if np.any(sockets):
        ext_orb = ext & (g["left_orbital_region"] | g["right_orbital_region"])
        if side == "L":
            ext_orb &= pos[:, 0] > 0.005
        elif side == "R":
            ext_orb &= pos[:, 0] < -0.005
        if np.any(ext_orb):
            ext_idx = np.flatnonzero(ext_orb)
            tree = cKDTree(pos[ext_idx])
            sock_idx = np.flatnonzero(sockets)
            d, nn = tree.query(pos[sock_idx], k=min(4, len(ext_idx)))
            if nn.ndim == 1:
                d, nn = d[:, None], nn[:, None]
            w = np.exp(-0.5 * (d / 0.0022) ** 2)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            fade = 1.0 - _smoothstep_c2(0.0005, 0.0055, d[:, 0])
            followed = (w[:, :, None] * out[ext_idx[nn]]).sum(axis=1) * fade[:, None]
            followed[:, 2] = np.minimum(followed[:, 2], 0.0002)
            out[sock_idx] = followed

    return out


# ---------------------------------------------------------------------------
# 4. Construct All 11 Anatomical Muscle Deformation Fields
# ---------------------------------------------------------------------------

def _nearest_skin_seed(pos: np.ndarray, ext_mask: np.ndarray, pt: np.ndarray, radius: float) -> np.ndarray:
    d = np.linalg.norm(pos - pt[None, :], axis=1)
    m = ext_mask & (d <= radius)
    if not np.any(m):
        idx = np.flatnonzero(ext_mask)
        best = idx[int(np.argmin(d[idx]))]
        m = np.zeros(len(pos), dtype=bool)
        m[best] = True
    return m


def _curved_surface_direction(
    pos: np.ndarray,
    normals: np.ndarray,
    origin_xyz: np.ndarray,
    normal_bias: float = 0.0,
) -> np.ndarray:
    """Unit contraction direction pulling each vertex along the curved surface toward origin."""
    raw = origin_xyz[None, :] - pos
    # Project onto local surface tangent plane so skin glides along underlying bone/fat pad
    proj = raw - np.einsum("ij,ij->i", raw, normals)[:, None] * normals
    t_dir = _normalize(proj)
    if abs(normal_bias) > 1e-9:
        t_dir = _normalize(t_dir + normal_bias * normals)
    return t_dir


def _laplacian_smooth_zone(
    delta: np.ndarray,
    geo: SurfaceGeodesicSystem,
    zone_mask: np.ndarray,
    n_iters: int = 10,
    alpha: float = 0.55,
) -> np.ndarray:
    """Apply localized surface-edge Laplacian smoothing strictly inside `zone_mask`."""
    zm = np.asarray(zone_mask, dtype=bool) & geo.exterior_skin
    if not np.any(zm) or n_iters <= 0:
        return delta
    out = delta.copy()
    a, b = geo.ext_edges[:, 0], geo.ext_edges[:, 1]
    keep = (~geo._lip_cross) & (~geo._lid_cross) & (~geo._nostril_cross)
    ea = np.concatenate([a[keep], b[keep]])
    eb = np.concatenate([b[keep], a[keep]])
    deg = np.maximum(np.bincount(ea, minlength=len(out)).astype(np.float64), 1.0)[:, None]
    for _ in range(n_iters):
        acc = np.zeros_like(out)
        np.add.at(acc, ea, out[eb])
        avg = acc / deg
        out[zm] = (1.0 - alpha) * out[zm] + alpha * avg[zm]
    return out


def build_muscle_deformation_fields(
    pos: np.ndarray,
    tris: np.ndarray,
    groups: dict[str, np.ndarray],
    joints: np.ndarray | None = None,
    *,
    geo: SurfaceGeodesicSystem | None = None,
    nlf_L: NasolabialTrajectory | None = None,
    nlf_R: NasolabialTrajectory | None = None,
) -> dict[str, MuscleDeformationField]:
    """Construct localized geodesic deformation fields for all 11 anatomical facial muscles.

    Returns a dictionary keyed by channel name (`<muscle>_L`, `<muscle>_R`, or `<muscle>`
    for midline muscles `orbicularis_oris` and `mentalis`). Every entry exposes anatomical
    origin, insertion, contraction direction, geodesic influence mask, and regularized delta.
    """
    p = np.asarray(pos, dtype=np.float64)
    normals = compute_vertex_normals(p, tris)
    if geo is None:
        lm = extract_anatomical_landmarks(p, tris, groups, joints)
        geo = SurfaceGeodesicSystem(p, tris, groups, lm)
    else:
        lm = geo.landmarks
    if nlf_L is None:
        nlf_L = extract_nasolabial_trajectory(geo, "L")
    if nlf_R is None:
        nlf_R = extract_nasolabial_trajectory(geo, "R")

    sc = lm.face_scale
    ext = geo.exterior_skin
    g = groups
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Rigid nasal bridge + tip cartilage protection mask (for LLSAN / nasal coupling):
    # Strictly 0 along dorsal bridge & tip cartilage midline, smoothly rising to 1 on lateral ala & sidewall.
    nose_bridge_core = (
        g["nose_region"]
        & (np.abs(x) < 0.0068 * sc)
        & (y > lm.nose_tip[1] - 0.006 * sc)
    ) | (
        g["nose_region"]
        & (np.abs(x) < 0.0082 * sc)
        & (z > lm.nose_tip[2] - 0.007 * sc)
    )
    lat_from_bridge = _smoothstep_c2(0.0055 * sc, 0.0115 * sc, np.abs(x))
    above_lip = _smoothstep_c2(lm.upper_lip_top[1] - 0.002 * sc, lm.nose_tip[1] - 0.002 * sc, y)
    bridge_protect = 1.0 - above_lip * (1.0 - lat_from_bridge)
    bridge_protect = np.where(nose_bridge_core, 0.0, bridge_protect)

    fields: dict[str, MuscleDeformationField] = {}

    def _side_data(side: str):
        sgn = 1.0 if side == "L" else -1.0
        sword = "left" if side == "L" else "right"
        corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
        ala = lm.ala_L if side == "L" else lm.ala_R
        eye_c = lm.eye_center_L if side == "L" else lm.eye_center_R
        in_c = lm.inner_canthus_L if side == "L" else lm.inner_canthus_R
        out_c = lm.outer_canthus_L if side == "L" else lm.outer_canthus_R
        llid = lm.lower_lid_mid_L if side == "L" else lm.lower_lid_mid_R
        malar = lm.malar_L if side == "L" else lm.malar_R
        zyg = lm.zygoma_arch_L if side == "L" else lm.zygoma_arch_R
        jaw = lm.jaw_angle_L if side == "L" else lm.jaw_angle_R
        nlf = nlf_L if side == "L" else nlf_R
        return sgn, sword, corner, ala, eye_c, in_c, out_c, llid, malar, zyg, jaw, nlf

    for side in ("L", "R"):
        sgn, sword, corner, ala, eye_c, in_c, out_c, llid, malar, zyg, jaw, nlf = _side_data(side)
        sx = sgn * x
        # Partition-of-unity midline gate: equals 0.5 at x=0 (so Left + Right = 1.0 seamlessly
        # across Cupid's bow & philtrum!) and strictly 0.0 for sx <= -4.4 mm (strict L/R isolation!).
        pou_gate = _smoothstep_c2(-0.0044, 0.0044, sx)
        # Antisymmetric lateral gate for X-direction displacements (0 at midline so Left+Right never splits x=0)
        lat_gate = _smoothstep_c2(0.0, 0.0065 * sc, sx)
        mid_gate = pou_gate
        side_ext = ext & (sx > -0.0045)
        y_canth = 0.5 * (in_c[1] + out_c[1])

        # Helper: broad, ultra-soft rounded malar/nasolabial cheek cushion (zero sharp ridge/groove!)
        d_nlf = nlf.signed_dist_m
        nlf_mid_pt = nlf.curve_points[len(nlf.curve_points) // 2]
        nlf_sh_center = np.array([
            sgn * (abs(nlf_mid_pt[0]) + 0.0120 * sc),
            nlf_mid_pt[1] + 0.0060 * sc,
            nlf_mid_pt[2] - 0.0025 * sc,
        ])
        dist_sh_dome = np.linalg.norm(p - nlf_sh_center[None, :], axis=1)
        # Broad 23 mm rounded cheek pad gently rising lateral to the parenthesis fold
        lat_shoulder = (
            _smoothstep_c2(-0.0025 * sc, 0.0115 * sc, d_nlf)
            * np.exp(-0.5 * (dist_sh_dome / (0.0225 * sc)) ** 2)
            * _smoothstep_c2(corner[1] - 0.008 * sc, corner[1] + 0.009 * sc, y)
            * (1.0 - _smoothstep_c2(llid[1] - 0.014 * sc, llid[1] + 0.002 * sc, y))
            * lat_gate
        )
        med_taut = (
            _smoothstep_c2(0.0010 * sc, -0.0080 * sc, d_nlf)
            * np.exp(-0.5 * (np.abs(d_nlf) / (0.011 * sc)) ** 2)
            * _smoothstep_c2(corner[1] - 0.002 * sc, corner[1] + 0.008 * sc, y)
            * (1.0 - _smoothstep_c2(ala[1] - 0.002 * sc, ala[1] + 0.008 * sc, y))
            * pou_gate
        )
        tether = (
            _gauss(d_nlf, 0.0, 0.0042 * sc)
            * _smoothstep_c2(corner[1] - 0.004 * sc, corner[1] + 0.009 * sc, y)
            * (1.0 - _smoothstep_c2(ala[1] - 0.004 * sc, ala[1] + 0.005 * sc, y))
            * lat_gate
        )

        # ---- 1. ZYGOMATICUS MAJOR ----
        # Origin: lateral zygomatic arch; Insertion: oral commissure / modiolus
        zm_orig = zyg + np.array([sgn * 0.002 * sc, 0.001 * sc, -0.004 * sc])
        zm_ins = corner + np.array([sgn * 0.001 * sc, 0.0, -0.001 * sc])
        zm_orig_m = _nearest_skin_seed(p, side_ext, zm_orig, 0.008 * sc)
        zm_ins_m = _nearest_skin_seed(p, side_ext, zm_ins, 0.007 * sc)

        # Geodesic influence from insertion along muscle belly toward origin (cut lids/nostril)
        d_ins = geo.geodesic_distance(zm_ins_m, cut_lips=False, cut_lids=True, cut_nostril=True, side="both", limit=0.075 * sc)
        seg = zm_orig - zm_ins
        seg_len = max(float(np.linalg.norm(seg)), 1e-6)
        t_along = np.clip(np.einsum("ij,j->i", p - zm_ins, seg) / (seg_len ** 2), 0.0, 1.0)
        closest_seg = zm_ins[None, :] + t_along[:, None] * seg[None, :]
        perp_belly = np.linalg.norm(p - closest_seg, axis=1)

        # Smooth C2 paranasal attenuation (NO binary vertex-group cliff along nose_region!)
        nose_smooth_gate = 1.0 - 0.74 * (
            (1.0 - _smoothstep_c2(0.005 * sc, 0.017 * sc, np.abs(x)))
            * _smoothstep_c2(lm.upper_lip_top[1] - 0.001 * sc, lm.nose_tip[1] + 0.005 * sc, y)
        )
        m_zm = (
            (1.0 - _smoothstep_c2(0.016 * sc, 0.066 * sc, np.where(np.isfinite(d_ins), d_ins, 1.0)))
            * (1.0 - _smoothstep_c2(0.022 * sc, 0.054 * sc, perp_belly))
            * _smoothstep_c2(lm.chin_center[1] - 0.004 * sc, corner[1] - 0.018 * sc, y)
            * (1.0 - _smoothstep_c2(llid[1] - 0.014 * sc, y_canth + 0.002 * sc, y))
            * pou_gate
            * nose_smooth_gate
        )
        m_zm[~side_ext] = 0.0

        cdir_zm = _curved_surface_direction(p, normals, zm_orig)
        raw_zm = np.zeros_like(p)
        pull_env = (1.0 - _smoothstep_c2(0.007 * sc, 0.038 * sc, np.where(np.isfinite(d_ins), d_ins, 1.0))) * m_zm
        # Natural taut crescent smile sweep: corners wrap posteriorly around cheek while central-to-lateral
        # upper lip glides smoothly OVER the anterior upper dental arch; lower-lip corner tapers up
        # toward upper commissure for crisp pointed crescent smile tips (never boxy/square!).
        corner_focus = (1.0 - _smoothstep_c2(0.004 * sc, 0.020 * sc, np.where(np.isfinite(d_ins), d_ins, 1.0))) * lat_gate
        ll_corner_taper = (
            (g["lower_lip"] | g["lower_lip_region"]).astype(np.float64)
            * _smoothstep_c2(abs(corner[0]) - 0.010 * sc, abs(corner[0]) - 0.001 * sc, sx)
            * corner_focus
        )
        # Attenuate cheek bulge over rigid zygomatic arch retaining ligament (|x| > 42mm) so outer
        # cheekbone silhouette stays a 100% smooth convex curve (ZERO diagonal buckle!)
        zyg_taper = 1.0 - _smoothstep_c2(0.042 * sc, 0.058 * sc, sx)
        lat_shoulder_smooth = lat_shoulder * zyg_taper
        raw_zm[:, 0] = sgn * (0.0054 * pull_env + 0.0024 * corner_focus) * sc * lat_gate * (0.35 + 0.65 * zyg_taper)
        # Broad, soft convex cheek-pad cushion (differential tissue displacement, zero engraved trench!)
        raw_zm += (0.0014 * sc * lat_shoulder_smooth)[:, None] * normals
        raw_zm[:, 1] += 0.0015 * sc * lat_shoulder_smooth + 0.0016 * sc * ll_corner_taper
        raw_zm[:, 0] += sgn * 0.0010 * sc * lat_shoulder_smooth
        raw_zm += (-0.00016 * sc * med_taut)[:, None] * normals
        raw_zm += (-0.00001 * sc * tether)[:, None] * normals

        # Wide smooth thin-plate domain extending across midline (-20 mm) BEFORE pou_gate so
        # Left + Right = 1.000 seamlessly at x=0 with ZERO central upper-lip U-sag!
        wide_cheek = ext & (sx > -0.020 * sc) & (y > lm.chin_center[1] - 0.012 * sc) & (y < y_canth + 0.006 * sc) & (~nose_bridge_core)
        ulip_arch_full = (g["upper_lip"] | g["upper_lip_region"]).astype(np.float64) * (1.0 - _smoothstep_c2(0.018 * sc, 0.028 * sc, np.abs(x))) * (1.0 - _smoothstep_c2(ala[1] - 0.006 * sc, ala[1] + 0.002 * sc, y))
        raw_zm[:, 1] += (0.0038 * pull_env + 0.0028 * corner_focus + 0.0018 * ulip_arch_full) * sc
        raw_zm[:, 2] += (-0.0044 * pull_env - 0.0024 * corner_focus - 0.0004 * ulip_arch_full) * sc
        pin_zm = 0.12 + 2.2 * np.maximum(pull_env, np.maximum(lat_shoulder_smooth, ulip_arch_full))
        delta_zm = geo.regularize_displacement(
            raw_zm, wide_cheek, pin_zm,
            bend_weight=2.6, membrane_weight=0.06,
            cut_lips=False, cut_lids=True, cut_nostril=True,
        )
        # Gentle volume-preserving normal bulge on compressed malar cheek
        comp_zm = compute_tangential_compression_per_vertex(p, delta_zm, tris)
        malar_d = geo.geodesic_distance(
            _nearest_skin_seed(p, side_ext, malar, 0.009 * sc),
            cut_lips=True, cut_lids=True, cut_nostril=True, side=side, limit=0.050 * sc,
        )
        malar_env = (1.0 - _smoothstep_c2(0.012 * sc, 0.044 * sc, np.where(np.isfinite(malar_d), malar_d, 1.0))) * lat_gate
        bulge_raw = (np.clip(comp_zm, 0.0, 0.15) * 0.0055 * sc * malar_env)[:, None] * normals
        bulge_smooth = geo.regularize_displacement(
            bulge_raw, wide_cheek, 0.25 + 1.4 * malar_env,
            bend_weight=3.4, membrane_weight=0.09, cut_lips=True, cut_lids=True, cut_nostril=True,
        )
        delta_zm = delta_zm + bulge_smooth
        delta_zm = transfer_interior_surfaces(delta_zm, geo, side=side)
        fields[f"zygomaticus_major_{side}"] = MuscleDeformationField(
            muscle_name="zygomaticus_major",
            channel_name=f"zygomaticus_major_{side}",
            side=side,
            origin_xyz=zm_orig,
            insertion_xyz=zm_ins,
            origin_mask=zm_orig_m,
            insertion_mask=zm_ins_m,
            contraction_dir=cdir_zm,
            influence_mask=np.clip(np.maximum(m_zm, lat_shoulder), 0.0, 1.0),
            delta=delta_zm,
        )

        # ---- 2. ZYGOMATICUS MINOR ----
        # Origin: anterior-inferior zygoma (malar eminence); Insertion: lateral upper lip / mid-NLF
        zmin_orig = malar + np.array([sgn * 0.006 * sc, 0.003 * sc, -0.002 * sc])
        zmin_ins = np.array([sgn * (abs(corner[0]) * 0.72), lm.upper_lip_top[1] - 0.002 * sc, corner[2] + 0.005 * sc])
        zmin_orig_m = _nearest_skin_seed(p, side_ext, zmin_orig, 0.007 * sc)
        zmin_ins_m = _nearest_skin_seed(p, side_ext, zmin_ins, 0.006 * sc)
        m_zmin = (
            geo.geodesic_mask(zmin_ins_m | zmin_orig_m, 0.008 * sc, 0.042 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side="both")
            * _smoothstep_c2(corner[1] - 0.002 * sc, lm.upper_lip_top[1] - 0.002 * sc, y)
            * (1.0 - _smoothstep_c2(llid[1] - 0.012 * sc, y_canth + 0.002 * sc, y))
            * pou_gate
        )
        m_zmin[g["lower_lip"] | g["lower_lip_region"]] = 0.0
        cdir_zmin = _curved_surface_direction(p, normals, zmin_orig)
        raw_zmin = np.zeros_like(p)
        raw_zmin[:, 0] = sgn * 0.0018 * sc * m_zmin * lat_gate
        raw_zmin[:, 1] = 0.0038 * sc * m_zmin
        raw_zmin[:, 2] = 0.0008 * sc * m_zmin
        raw_zmin += (0.0010 * sc * lat_shoulder)[:, None] * normals
        delta_zmin = geo.regularize_displacement(
            raw_zmin, (m_zmin > 0.002) | wide_cheek, 0.18 + 1.8 * m_zmin,
            bend_weight=2.6, membrane_weight=0.07, cut_lips=True, cut_lids=True, cut_nostril=True,
            hard_zero_mask=g["lower_lip"] | g["lower_lip_region"],
        ) * pou_gate[:, None]
        fields[f"zygomaticus_minor_{side}"] = MuscleDeformationField(
            muscle_name="zygomaticus_minor",
            channel_name=f"zygomaticus_minor_{side}",
            side=side,
            origin_xyz=zmin_orig,
            insertion_xyz=zmin_ins,
            origin_mask=zmin_orig_m,
            insertion_mask=zmin_ins_m,
            contraction_dir=cdir_zmin,
            influence_mask=m_zmin,
            delta=delta_zmin,
        )

        # ---- 3. LEVATOR LABII SUPERIORIS (LLS) ----
        # Origin: infraorbital rim; Insertion: mid-upper lip (smooth uniform arch across philtrum,
        # zero midline dip and zero midline spike!)
        lls_orig = np.array([sgn * (abs(llid[0]) * 0.78), llid[1] - 0.011 * sc, llid[2] + 0.008 * sc])
        lls_ins = np.array([sgn * (abs(corner[0]) * 0.50), lm.upper_lip_top[1] - 0.001 * sc, lm.mouth_center[2]])
        lls_orig_m = _nearest_skin_seed(p, side_ext, lls_orig, 0.006 * sc)
        lls_ins_m = _nearest_skin_seed(p, side_ext, lls_ins, 0.007 * sc) | _nearest_skin_seed(p, ext, np.array([0.0, lm.upper_lip_top[1] - 0.001 * sc, lm.mouth_center[2]]), 0.006 * sc)
        m_lls_full = (
            geo.geodesic_mask(lls_ins_m, 0.008 * sc, 0.036 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side="both")
            * _smoothstep_c2(lm.mouth_center[1] - 0.002 * sc, lm.upper_lip_top[1] - 0.004 * sc, y)
            * (1.0 - _smoothstep_c2(llid[1] - 0.010 * sc, llid[1] + 0.002 * sc, y))
            * bridge_protect
        )
        m_lls_full[g["lower_lip"] | g["lower_lip_region"]] = 0.0
        m_lls = m_lls_full * pou_gate
        cdir_lls = _curved_surface_direction(p, normals, lls_orig)
        arch_prof = 0.88 + 0.12 * _smoothstep_c2(0.004 * sc, 0.013 * sc, np.abs(x))
        raw_lls = np.zeros_like(p)
        raw_lls[:, 0] = sgn * 0.0004 * sc * m_lls_full * lat_gate
        raw_lls[:, 1] = 0.0029 * sc * m_lls_full * arch_prof
        raw_lls[:, 2] = 0.0004 * sc * m_lls_full * arch_prof
        wide_lls = ext & (sx > -0.020 * sc) & ((m_lls_full > 0.002) | g["upper_lip_region"])
        delta_lls = geo.regularize_displacement(
            raw_lls, wide_lls, 0.18 + 2.0 * m_lls_full,
            bend_weight=2.2, membrane_weight=0.06, cut_lips=True, cut_lids=True, cut_nostril=True,
            hard_zero_mask=g["lower_lip"] | g["lower_lip_region"] | nose_bridge_core,
        )
        fields[f"levator_labii_superioris_{side}"] = MuscleDeformationField(
            muscle_name="levator_labii_superioris",
            channel_name=f"levator_labii_superioris_{side}",
            side=side,
            origin_xyz=lls_orig,
            insertion_xyz=lls_ins,
            origin_mask=lls_orig_m,
            insertion_mask=lls_ins_m,
            contraction_dir=cdir_lls,
            influence_mask=m_lls,
            delta=delta_lls,
        )

        # ---- 4. LEVATOR LABII SUPERIORIS ALAEQUE NASI (LLSAN) ----
        # Origin: frontal process of maxilla beside medial canthus
        # Insertion: lateral nasal ala + medial-superior upper lip
        llsan_orig = in_c + np.array([-sgn * 0.005 * sc, -0.006 * sc, 0.008 * sc])
        llsan_ins_ala = ala.copy()
        llsan_ins_lip = np.array([sgn * (abs(ala[0]) * 0.65), lm.upper_lip_top[1] + 0.001 * sc, lm.mouth_center[2]])
        llsan_orig_m = _nearest_skin_seed(p, side_ext, llsan_orig, 0.006 * sc)
        llsan_ins_m = (
            _nearest_skin_seed(p, side_ext, llsan_ins_ala, 0.006 * sc)
            | _nearest_skin_seed(p, side_ext, llsan_ins_lip, 0.006 * sc)
        )
        d_llsan = geo.geodesic_distance(
            llsan_ins_m, cut_lips=True, cut_lids=True, cut_nostril=True, side="both", limit=0.044 * sc
        )
        m_llsan = (
            (1.0 - _smoothstep_c2(0.007 * sc, 0.035 * sc, np.where(np.isfinite(d_llsan), d_llsan, 1.0)))
            * _smoothstep_c2(lm.mouth_center[1] - 0.001 * sc, lm.upper_lip_top[1] - 0.002 * sc, y)
            * (1.0 - _smoothstep_c2(in_c[1] - 0.003 * sc, in_c[1] + 0.008 * sc, y))
            * pou_gate
            * bridge_protect
        )
        m_llsan[g["lower_lip"] | g["lower_lip_region"] | nose_bridge_core] = 0.0
        cdir_llsan = _curved_surface_direction(p, normals, llsan_orig)

        ala_focus = _gauss(y, ala[1], 0.009 * sc) * _smoothstep_c2(0.0062 * sc, 0.0110 * sc, sx) * (1.0 - _smoothstep_c2(0.022 * sc, 0.031 * sc, sx))
        paranasal_focus = _gauss(y, ala[1] + 0.013 * sc, 0.011 * sc) * _smoothstep_c2(0.0055 * sc, 0.0102 * sc, sx) * (1.0 - _smoothstep_c2(0.024 * sc, 0.034 * sc, sx))
        ulip_med_focus = _gauss(y, lm.upper_lip_top[1], 0.009 * sc) * pou_gate * (0.68 + 0.32 * _smoothstep_c2(0.003 * sc, 0.011 * sc, np.abs(x))) * (1.0 - _smoothstep_c2(0.016 * sc, 0.026 * sc, np.abs(x)))

        raw_llsan = np.zeros_like(p)
        lift_comb = np.clip(1.00 * ala_focus + 0.85 * paranasal_focus + 0.65 * ulip_med_focus, 0.0, 1.25)
        raw_llsan[:, 0] += sgn * (0.0019 * ala_focus - 0.0016 * paranasal_focus) * sc * lat_gate
        raw_llsan[:, 1] += (0.0027 * lift_comb) * sc
        raw_llsan[:, 2] += (0.0008 * ala_focus + 0.0006 * ulip_med_focus) * sc
        raw_llsan += (0.0012 * sc * paranasal_focus)[:, None] * normals
        raw_llsan *= m_llsan[:, None]

        delta_llsan = geo.regularize_displacement(
            raw_llsan, (m_llsan > 0.002), 0.22 + 2.2 * m_llsan,
            bend_weight=1.7, membrane_weight=0.05, cut_lips=True, cut_lids=True, cut_nostril=True,
            hard_zero_mask=g["lower_lip"] | g["lower_lip_region"] | nose_bridge_core,
        ) * pou_gate[:, None]
        delta_llsan = transfer_interior_surfaces(delta_llsan, geo, side=side)
        fields[f"levator_labii_superioris_alaeque_nasi_{side}"] = MuscleDeformationField(
            muscle_name="levator_labii_superioris_alaeque_nasi",
            channel_name=f"levator_labii_superioris_alaeque_nasi_{side}",
            side=side,
            origin_xyz=llsan_orig,
            insertion_xyz=llsan_ins_ala,
            origin_mask=llsan_orig_m,
            insertion_mask=llsan_ins_m,
            contraction_dir=cdir_llsan,
            influence_mask=m_llsan,
            delta=delta_llsan,
        )

        # ---- 5. LEVATOR ANGULI ORIS (LAO) ----
        # Origin: canine fossa; Insertion: oral commissure
        lao_orig = np.array([sgn * (abs(corner[0]) + 0.004 * sc), ala[1] - 0.001 * sc, corner[2] + 0.002 * sc])
        lao_ins = corner.copy()
        lao_orig_m = _nearest_skin_seed(p, side_ext, lao_orig, 0.006 * sc)
        lao_ins_m = _nearest_skin_seed(p, side_ext, lao_ins, 0.006 * sc)
        m_lao = (
            geo.geodesic_mask(lao_ins_m, 0.005 * sc, 0.030 * sc, cut_lips=False, cut_lids=True, cut_nostril=True, side=side)
            * _smoothstep_c2(corner[1] - 0.012 * sc, corner[1] - 0.002 * sc, y)
            * (1.0 - _smoothstep_c2(ala[1] + 0.004 * sc, ala[1] + 0.016 * sc, y))
            * mid_gate
        )
        cdir_lao = _curved_surface_direction(p, normals, lao_orig)
        raw_lao = np.zeros_like(p)
        raw_lao[:, 0] = -sgn * 0.0008 * sc * m_lao
        raw_lao[:, 1] = 0.0062 * sc * m_lao
        raw_lao[:, 2] = -0.0016 * sc * m_lao
        delta_lao = geo.regularize_displacement(
            raw_lao, m_lao > 0.005, 0.2 + 1.8 * m_lao,
            bend_weight=1.6, membrane_weight=0.05, cut_lips=False, cut_lids=True, cut_nostril=True,
        ) * m_lao[:, None]
        fields[f"levator_anguli_oris_{side}"] = MuscleDeformationField(
            muscle_name="levator_anguli_oris",
            channel_name=f"levator_anguli_oris_{side}",
            side=side,
            origin_xyz=lao_orig,
            insertion_xyz=lao_ins,
            origin_mask=lao_orig_m,
            insertion_mask=lao_ins_m,
            contraction_dir=cdir_lao,
            influence_mask=m_lao,
            delta=delta_lao,
        )

        # ---- 6. RISORIUS ----
        # Origin: parotid-masseteric fascia; Insertion: modiolus / oral commissure
        ris_orig = np.array([sgn * (abs(zyg[0]) + 0.002 * sc), corner[1] + 0.004 * sc, jaw[2] - 0.006 * sc])
        ris_ins = corner + np.array([sgn * 0.002 * sc, 0.0, 0.0])
        ris_orig_m = _nearest_skin_seed(p, side_ext, ris_orig, 0.008 * sc)
        ris_ins_m = _nearest_skin_seed(p, side_ext, ris_ins, 0.006 * sc)
        m_ris = (
            geo.geodesic_mask(ris_ins_m, 0.006 * sc, 0.038 * sc, cut_lips=False, cut_lids=True, cut_nostril=True, side=side)
            * _gauss(y, corner[1] + 0.001 * sc, 0.016 * sc)
            * mid_gate
        )
        cdir_ris = _curved_surface_direction(p, normals, ris_orig)
        raw_ris = np.zeros_like(p)
        raw_ris[:, 0] = sgn * 0.0065 * sc * m_ris
        raw_ris[:, 1] = 0.0004 * sc * m_ris
        raw_ris[:, 2] = -0.0036 * sc * m_ris
        delta_ris = geo.regularize_displacement(
            raw_ris, m_ris > 0.005, 0.2 + 1.6 * m_ris,
            bend_weight=1.8, membrane_weight=0.06, cut_lips=False, cut_lids=True, cut_nostril=True,
        ) * m_ris[:, None]
        fields[f"risorius_{side}"] = MuscleDeformationField(
            muscle_name="risorius",
            channel_name=f"risorius_{side}",
            side=side,
            origin_xyz=ris_orig,
            insertion_xyz=ris_ins,
            origin_mask=ris_orig_m,
            insertion_mask=ris_ins_m,
            contraction_dir=cdir_ris,
            influence_mask=m_ris,
            delta=delta_ris,
        )

        # ---- 7. BUCCINATOR ----
        # Origin: pterygomandibular raphe / lateral cheek wall; Insertion: modiolus & lateral lips
        buc_orig = np.array([sgn * (abs(jaw[0]) + 0.002 * sc), corner[1] + 0.002 * sc, jaw[2] + 0.004 * sc])
        buc_ins = corner + np.array([sgn * 0.004 * sc, 0.0, -0.002 * sc])
        buc_orig_m = _nearest_skin_seed(p, side_ext, buc_orig, 0.009 * sc)
        buc_ins_m = _nearest_skin_seed(p, side_ext, buc_ins, 0.007 * sc)
        m_buc = (
            geo.geodesic_mask(buc_ins_m, 0.008 * sc, 0.042 * sc, cut_lips=False, cut_lids=True, cut_nostril=True, side=side)
            * _smoothstep_c2(lm.chin_center[1] + 0.008 * sc, corner[1] - 0.008 * sc, y)
            * (1.0 - _smoothstep_c2(malar[1] - 0.004 * sc, malar[1] + 0.012 * sc, y))
            * _smoothstep_c2(0.010 * sc, 0.020 * sc, sx)
            * mid_gate
        )
        cdir_buc = _curved_surface_direction(p, normals, buc_orig, normal_bias=-0.18)
        raw_buc = np.zeros_like(p)
        # Controlled gentle cheek seating (no sunken/hollow collapse!)
        raw_buc[:, 0] = sgn * 0.0026 * sc * m_buc
        raw_buc[:, 2] = -0.0034 * sc * m_buc
        raw_buc += (-0.0010 * sc * m_buc * _gauss(sx, abs(corner[0]) + 0.011 * sc, 0.009 * sc))[:, None] * normals
        delta_buc = geo.regularize_displacement(
            raw_buc, m_buc > 0.005, 0.25 + 1.6 * m_buc,
            bend_weight=2.2, membrane_weight=0.08, cut_lips=False, cut_lids=True, cut_nostril=True,
        ) * m_buc[:, None]
        fields[f"buccinator_{side}"] = MuscleDeformationField(
            muscle_name="buccinator",
            channel_name=f"buccinator_{side}",
            side=side,
            origin_xyz=buc_orig,
            insertion_xyz=buc_ins,
            origin_mask=buc_orig_m,
            insertion_mask=buc_ins_m,
            contraction_dir=cdir_buc,
            influence_mask=m_buc,
            delta=delta_buc,
        )

        # ---- 8. ORBICULARIS OCULI (Lower eyelid & lateral orbital squint) ----
        # Origin/anchor: medial palpebral ligament (inner canthus); concentric palpebral + orbital fibers
        oo_orig = in_c.copy()
        oo_ins = np.array([out_c[0], llid[1], 0.5 * (out_c[2] + llid[2])])
        oo_orig_m = _nearest_skin_seed(p, side_ext, oo_orig, 0.006 * sc)
        oo_ins_m = _nearest_skin_seed(p, side_ext, llid, 0.009 * sc) | _nearest_skin_seed(p, side_ext, out_c, 0.008 * sc)

        # Geodesic with PALPEBRAL FISSURE CUT so lower-lid elevation NEVER leaks onto upper lid!
        y_canth = 0.5 * (in_c[1] + out_c[1])
        lower_lid_seeds = side_ext & g[f"{sword}_orbital_region"] & (y < y_canth - 0.0005)
        d_llid = geo.geodesic_distance(lower_lid_seeds, cut_lips=True, cut_lids=True, cut_nostril=True, side=side, limit=0.052 * sc)
        lat_canth_seeds = _nearest_skin_seed(p, side_ext, out_c, 0.006 * sc)
        d_latc = geo.geodesic_distance(lat_canth_seeds, cut_lips=True, cut_lids=True, cut_nostril=True, side=side, limit=0.036 * sc)

        m_oo_lower = (
            (1.0 - _smoothstep_c2(0.005 * sc, 0.036 * sc, np.where(np.isfinite(d_llid), d_llid, 1.0)))
            * (1.0 - _smoothstep_c2(y_canth - 0.001 * sc, y_canth + 0.003 * sc, y))
            * lat_gate
        )
        m_oo_lat = (
            (1.0 - _smoothstep_c2(0.005 * sc, 0.028 * sc, np.where(np.isfinite(d_latc), d_latc, 1.0)))
            * _smoothstep_c2(abs(eye_c[0]) - 0.002 * sc, abs(out_c[0]) - 0.002 * sc, sx)
            * (1.0 - _smoothstep_c2(y_canth + 0.008 * sc, y_canth + 0.016 * sc, y))
            * lat_gate
        )
        m_oo = np.clip(np.maximum(m_oo_lower, m_oo_lat), 0.0, 1.0)
        # Strictly protect upper eyelid above canthal line (palpebral fissure barrier: zero upper-lid leak!)
        canth_span = max(abs(out_c[0] - in_c[0]), 0.015)
        u_lid = (sx - abs(in_c[0])) / canth_span
        upper_lid_protect = g[f"{sword}_orbital_region"] & (y >= y_canth + 0.0005) & (sx < abs(out_c[0]) - 0.001 * sc)
        m_oo[upper_lid_protect] = 0.0

        cdir_oo = _curved_surface_direction(p, normals, oo_orig)
        # Smooth tear-trough-free arch: localized near lash margin, blending seamlessly into a wide
        # isotropic infraorbital Gaussian as y descends onto the cheek (ZERO vertical tear-trough cliff!)
        near_rim = np.exp(-0.5 * ((y - llid[1]) / (0.0065 * sc)) ** 2)
        lid_arch_rim = _smoothstep_c2(-0.18, 0.24, u_lid) * (1.0 - _smoothstep_c2(0.76, 1.22, u_lid))
        wide_infra_dome = np.exp(
            -0.5 * (((sx - abs(eye_c[0])) / (0.023 * sc)) ** 2 + ((y - (llid[1] - 0.009 * sc)) / (0.018 * sc)) ** 2)
        ) * lat_gate
        smooth_arch = near_rim * lid_arch_rim + (1.0 - near_rim) * wide_infra_dome
        pretarsal_roll = (
            _gauss(y, llid[1] - 0.0046 * sc, 0.0040 * sc)
            * _smoothstep_c2(llid[1] - 0.0008 * sc, llid[1] - 0.0030 * sc, y)
            * _smoothstep_c2(-0.16, 0.22, u_lid) * (1.0 - _smoothstep_c2(0.78, 1.22, u_lid))
        )

        w_sphere = m_oo_lower * (0.20 + 0.80 * smooth_arch)
        # Keep lateral canthus gather compact & gentle so it NEVER collides with malar cheek lift
        # along the outer zygomatic bone silhouette!
        zyg_guard = 1.0 - _smoothstep_c2(0.043 * sc, 0.056 * sc, sx)
        raw_oo = _spherical_eyelid_elevation(p, eye_c, w_sphere * (0.25 + 0.75 * zyg_guard), angle_rad=math.radians(13.5), lateral_gather=math.radians(1.2), sgn=sgn)
        raw_oo[:, 0] += -sgn * 0.0006 * sc * m_oo_lat * zyg_guard
        raw_oo[:, 1] += 0.0005 * sc * m_oo_lat * zyg_guard
        raw_oo += (0.0011 * sc * m_oo_lower * pretarsal_roll * zyg_guard)[:, None] * normals

        # Solve thin-plate PDE over WIDE infraorbital + malar + paranasal cheek domain (NO narrow post-clip!)
        wide_orb = (
            side_ext
            & (y > corner[1] - 0.005 * sc)
            & (y < y_canth + 0.016 * sc)
            & (~nose_bridge_core)
        )
        pin_oo = 0.10 + 2.2 * (m_oo * (0.35 + 0.65 * near_rim))
        delta_oo = geo.regularize_displacement(
            raw_oo, wide_orb, pin_oo,
            bend_weight=3.6, membrane_weight=0.09, cut_lips=True, cut_lids=True, cut_nostril=True,
            hard_zero_mask=upper_lid_protect,
        ) * lat_gate[:, None]
        # Extra Laplacian smoothing strictly over infraorbital-zygomatic transition (below lash rim)
        # so the outer cheekbone silhouette is 100% smooth and unbuckled!
        lat_smooth_zone = side_ext & (y < llid[1] - 0.0025 * sc) & (y > corner[1] - 0.004 * sc)
        delta_oo = _laplacian_smooth_zone(delta_oo, geo, lat_smooth_zone, n_iters=12, alpha=0.55)
        delta_oo[upper_lid_protect] = 0.0
        delta_oo = enforce_eyelid_contact_and_thickness(delta_oo, p, tris, g, side)
        delta_oo = transfer_interior_surfaces(delta_oo, geo, side=side)
        fields[f"orbicularis_oculi_{side}"] = MuscleDeformationField(
            muscle_name="orbicularis_oculi",
            channel_name=f"orbicularis_oculi_{side}",
            side=side,
            origin_xyz=oo_orig,
            insertion_xyz=oo_ins,
            origin_mask=oo_orig_m,
            insertion_mask=oo_ins_m,
            contraction_dir=cdir_oo,
            influence_mask=m_oo,
            delta=delta_oo,
        )

        # ---- 10. DEPRESSOR ANGULI ORIS (DAO) ----
        # Origin: oblique line of mandible; Insertion: modiolus / oral commissure
        dao_orig = np.array([sgn * (abs(corner[0]) + 0.010 * sc), lm.chin_center[1] - 0.002 * sc, lm.chin_center[2] - 0.012 * sc])
        dao_ins = corner.copy()
        dao_orig_m = _nearest_skin_seed(p, side_ext, dao_orig, 0.007 * sc)
        dao_ins_m = _nearest_skin_seed(p, side_ext, dao_ins, 0.006 * sc)
        m_dao = (
            geo.geodesic_mask(dao_ins_m, 0.006 * sc, 0.032 * sc, cut_lips=False, cut_lids=True, cut_nostril=True, side=side)
            * _smoothstep_c2(lm.chin_center[1] - 0.010 * sc, lm.chin_center[1] + 0.004 * sc, y)
            * (1.0 - _smoothstep_c2(corner[1] + 0.008 * sc, ala[1] - 0.004 * sc, y))
            * mid_gate
        )
        cdir_dao = _curved_surface_direction(p, normals, dao_orig)
        raw_dao = np.zeros_like(p)
        raw_dao[:, 0] = sgn * 0.0009 * sc * m_dao
        raw_dao[:, 1] = -0.0058 * sc * m_dao
        raw_dao[:, 2] = -0.0018 * sc * m_dao
        # Soft labiomandibular (marionette) shoulder lateral to depressed corner
        mar_sh = _gauss(sx, abs(corner[0]) + 0.008 * sc, 0.007 * sc) * _gauss(y, corner[1] - 0.010 * sc, 0.009 * sc) * mid_gate
        raw_dao += (0.0012 * sc * mar_sh)[:, None] * normals
        delta_dao = geo.regularize_displacement(
            raw_dao, m_dao > 0.005, 0.2 + 1.8 * m_dao,
            bend_weight=1.7, membrane_weight=0.06, cut_lips=False, cut_lids=True, cut_nostril=True,
        ) * m_dao[:, None]
        fields[f"depressor_anguli_oris_{side}"] = MuscleDeformationField(
            muscle_name="depressor_anguli_oris",
            channel_name=f"depressor_anguli_oris_{side}",
            side=side,
            origin_xyz=dao_orig,
            insertion_xyz=dao_ins,
            origin_mask=dao_orig_m,
            insertion_mask=dao_ins_m,
            contraction_dir=cdir_dao,
            influence_mask=m_dao,
            delta=delta_dao,
        )

    # ---- 9. ORBICULARIS ORIS (Midline circumferential sphincter) ----
    oo_mouth_orig = lm.mouth_center.copy()
    oo_mouth_ins = 0.5 * (lm.upper_lip_top + lm.lower_lip_bot)
    lip_seeds = (g["upper_lip"] | g["lower_lip"]) & ext
    m_oris = (
        geo.geodesic_mask(lip_seeds, 0.006 * sc, 0.026 * sc, cut_lips=False, cut_lids=True, cut_nostril=True, side="both")
        * (1.0 - _smoothstep_c2(lm.ala_L[1] - 0.006 * sc, lm.ala_L[1] + 0.003 * sc, y))
        * _smoothstep_c2(lm.chin_center[1] - 0.002 * sc, lm.lower_lip_bot[1] - 0.010 * sc, y)
    )
    cdir_oris = _curved_surface_direction(p, normals, oo_mouth_orig, normal_bias=0.35)
    raw_oris = np.zeros_like(p)
    w_mid_x = np.minimum(np.abs(x) / max(abs(lm.mouth_corner_L[0]), 0.015), 1.0)
    raw_oris[:, 0] = -np.sign(x) * 0.0062 * sc * w_mid_x * m_oris
    raw_oris[:, 2] = 0.0064 * sc * (1.0 - 0.55 * w_mid_x) * m_oris
    delta_oris = geo.regularize_displacement(
        raw_oris, m_oris > 0.005, 0.2 + 1.8 * m_oris,
        bend_weight=1.5, membrane_weight=0.05, cut_lips=False, cut_lids=True, cut_nostril=True,
    ) * m_oris[:, None]
    fields["orbicularis_oris"] = MuscleDeformationField(
        muscle_name="orbicularis_oris",
        channel_name="orbicularis_oris",
        side="mid",
        origin_xyz=oo_mouth_orig,
        insertion_xyz=oo_mouth_ins,
        origin_mask=lip_seeds,
        insertion_mask=lip_seeds,
        contraction_dir=cdir_oris,
        influence_mask=m_oris,
        delta=delta_oris,
    )

    # ---- 11. MENTALIS (Midline chin elevator & compressor) ----
    ment_orig = np.array([0.0, lm.lower_lip_bot[1] - 0.005 * sc, lm.chin_center[2] - 0.003 * sc])
    ment_ins = lm.chin_center.copy()
    ment_orig_m = _nearest_skin_seed(p, ext, ment_orig, 0.007 * sc)
    ment_ins_m = (g["chin_region"] & ext & (np.abs(x) < 0.022 * sc))
    m_ment = (
        geo.geodesic_mask(ment_ins_m, 0.004 * sc, 0.024 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side="both")
        * (1.0 - _smoothstep_c2(lm.mouth_center[1] - 0.002 * sc, lm.upper_lip_top[1], y))
    )
    m_ment[g["upper_lip"] | g["upper_lip_region"]] = 0.0
    cdir_ment = _curved_surface_direction(p, normals, ment_orig, normal_bias=0.25)
    raw_ment = np.zeros_like(p)
    raw_ment[:, 0] = -np.sign(x) * 0.0008 * sc * np.minimum(np.abs(x) / 0.018, 1.0) * m_ment
    raw_ment[:, 1] = 0.0054 * sc * m_ment
    raw_ment[:, 2] = 0.0028 * sc * m_ment
    delta_ment = geo.regularize_displacement(
        raw_ment, m_ment > 0.005, 0.2 + 1.8 * m_ment,
        bend_weight=1.6, membrane_weight=0.05, cut_lips=True, cut_lids=True, cut_nostril=True,
        hard_zero_mask=g["upper_lip"] | g["upper_lip_region"],
    ) * m_ment[:, None]
    fields["mentalis"] = MuscleDeformationField(
        muscle_name="mentalis",
        channel_name="mentalis",
        side="mid",
        origin_xyz=ment_orig,
        insertion_xyz=ment_ins,
        origin_mask=ment_orig_m,
        insertion_mask=ment_ins_m,
        contraction_dir=cdir_ment,
        influence_mask=m_ment,
        delta=delta_ment,
    )

    return fields


# ---------------------------------------------------------------------------
# 5. Cheek Fat-Pad Volume Redistribution & Midface Soft-Tissue Coupling
# ---------------------------------------------------------------------------

def _build_cheek_fatpad_delta(
    geo: SurfaceGeodesicSystem,
    nlf: NasolabialTrajectory,
    side: str,
    *,
    lift_scale: float = 1.0,
    eyelid_couple: float = 0.55,
) -> np.ndarray:
    """Construct volume-preserving malar fat-pad elevation + infraorbital/lower-lid coupling."""
    p = geo.pos
    g = geo.groups
    lm = geo.landmarks
    sc = lm.face_scale
    sgn = 1.0 if side == "L" else -1.0
    sword = "left" if side == "L" else "right"
    normals = compute_vertex_normals(p, geo.tris)
    ext = geo.exterior_skin
    sx = sgn * p[:, 0]
    y = p[:, 1]

    malar = lm.malar_L if side == "L" else lm.malar_R
    eye_c = lm.eye_center_L if side == "L" else lm.eye_center_R
    in_c = lm.inner_canthus_L if side == "L" else lm.inner_canthus_R
    out_c = lm.outer_canthus_L if side == "L" else lm.outer_canthus_R
    llid = lm.lower_lid_mid_L if side == "L" else lm.lower_lid_mid_R
    corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
    y_canth = 0.5 * (in_c[1] + out_c[1])

    mid_gate = _smoothstep_c2(-0.0044, 0.0044, sx)
    lat_gate = _smoothstep_c2(0.0, 0.0065 * sc, sx)
    side_ext = ext & (sx > -0.0045)
    upper_lid_protect = g[f"{sword}_orbital_region"] & (y >= y_canth + 0.0005) & (sx < abs(out_c[0]) - 0.001 * sc)

    # Smooth wide geodesic cheek fat-pad dome (malar + infraorbital + upper cheek; no sharp step under lid!)
    malar_seeds = _nearest_skin_seed(p, side_ext, malar, 0.012 * sc) | (
        g[f"{sword}_infraorbital_region"] & side_ext & (y < llid[1] - 0.003 * sc)
    )
    m_pad = (
        geo.geodesic_mask(malar_seeds, 0.010 * sc, 0.050 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side=side)
        * _smoothstep_c2(corner[1] - 0.016 * sc, corner[1] + 0.008 * sc, y)
        * (1.0 - _smoothstep_c2(llid[1] - 0.020 * sc, y_canth + 0.002 * sc, y))
        * lat_gate
        * (1.0 - 0.72 * (1.0 - _smoothstep_c2(0.005 * sc, 0.017 * sc, np.abs(p[:, 0]))) * _smoothstep_c2(lm.upper_lip_top[1] - 0.001 * sc, lm.nose_tip[1] + 0.005 * sc, y))
    )
    m_pad[upper_lid_protect | g["lower_lip"] | g["lower_lip_region"]] = 0.0

    # Broad, ultra-soft rounded cheek cushion lateral to parenthesis nasolabial fold
    d_nlf = nlf.signed_dist_m
    nlf_mid = nlf.curve_points[len(nlf.curve_points) // 2]
    sh_center = np.array([sgn * (abs(nlf_mid[0]) + 0.012 * sc), nlf_mid[1] + 0.006 * sc, nlf_mid[2] - 0.002 * sc])
    nlf_shoulder = (
        _smoothstep_c2(-0.0025 * sc, 0.0115 * sc, d_nlf)
        * np.exp(-0.5 * (np.linalg.norm(p - sh_center[None, :], axis=1) / (0.023 * sc)) ** 2)
        * _smoothstep_c2(corner[1] - 0.008 * sc, corner[1] + 0.009 * sc, y)
        * lat_gate
    )

    # 1. Superior + lateral malar tissue displacement with smooth retaining-ligament taper over
    # lateral zygomatic bone silhouette (|x| > 42 mm -> smooth curve, ZERO diagonal pinch welt!)
    zyg_taper = 1.0 - _smoothstep_c2(0.042 * sc, 0.058 * sc, sx)
    raw = np.zeros_like(p)
    malar_dome = np.exp(-0.5 * (np.linalg.norm(p - malar[None, :], axis=1) / (0.026 * sc)) ** 2) * lat_gate * (0.35 + 0.65 * zyg_taper)
    pad_core = m_pad * (0.45 + 0.55 * np.clip(0.55 * nlf_shoulder + 0.75 * malar_dome, 0.0, 1.0)) * (0.35 + 0.65 * zyg_taper)
    raw[:, 0] = sgn * 0.0013 * sc * lift_scale * pad_core
    raw[:, 1] = 0.0029 * sc * lift_scale * pad_core
    below_rim = 1.0 - _smoothstep_c2(llid[1] - 0.012 * sc, llid[1] - 0.002 * sc, y)
    bulge_profile = (0.0016 * malar_dome + 0.0011 * nlf_shoulder * zyg_taper) * sc * lift_scale * below_rim
    raw += bulge_profile[:, None] * normals

    # 2. Globe-conforming cheek-eyelid mechanical coupling: smooth tear-trough-free arch + pretarsal roll
    m_lid = np.zeros(len(p), dtype=np.float64)
    if eyelid_couple > 0.0:
        canth_span = max(abs(out_c[0] - in_c[0]), 0.015)
        u_lid = (sx - abs(in_c[0])) / canth_span
        near_rim = np.exp(-0.5 * ((y - llid[1]) / (0.0065 * sc)) ** 2)
        lid_arch_rim = _smoothstep_c2(-0.18, 0.24, u_lid) * (1.0 - _smoothstep_c2(0.76, 1.22, u_lid))
        wide_infra = np.exp(
            -0.5 * (((sx - abs(eye_c[0])) / (0.023 * sc)) ** 2 + ((y - (llid[1] - 0.009 * sc)) / (0.018 * sc)) ** 2)
        ) * lat_gate
        smooth_arch = near_rim * lid_arch_rim + (1.0 - near_rim) * wide_infra
        lower_orb = (
            g[f"{sword}_orbital_region"]
            & side_ext
            & (y < y_canth - 0.0005)
            & (y > llid[1] - 0.016 * sc)
        )
        m_lid = (
            geo.geodesic_mask(lower_orb, 0.004 * sc, 0.028 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side=side)
            * (1.0 - _smoothstep_c2(y_canth - 0.0012 * sc, y_canth + 0.0015 * sc, y))
            * lat_gate
        )
        m_lid[upper_lid_protect] = 0.0
        w_sphere = m_lid * (0.20 + 0.80 * smooth_arch) * eyelid_couple
        raw += _spherical_eyelid_elevation(p, eye_c, w_sphere, angle_rad=math.radians(9.8), lateral_gather=math.radians(1.5), sgn=sgn)
        pretarsal = (
            _gauss(y, llid[1] - 0.0046 * sc, 0.0040 * sc)
            * _smoothstep_c2(llid[1] - 0.0008 * sc, llid[1] - 0.0030 * sc, y)
            * _smoothstep_c2(-0.16, 0.22, u_lid) * (1.0 - _smoothstep_c2(0.78, 1.22, u_lid))
        )
        raw += (0.0011 * sc * eyelid_couple * m_lid * pretarsal)[:, None] * normals

    # 3. Wide C2 thin-plate regularization (zero vertical tear-trough cliff, zero cheek buckle!)
    wide_midface = (
        side_ext
        & (y > corner[1] - 0.022 * sc)
        & (y < y_canth + 0.006 * sc)
        & (~(g["nose_region"] & (sx < 0.006 * sc)))
    )
    pin = 0.12 + 1.8 * np.maximum(np.maximum(m_pad, nlf_shoulder), m_lid)
    delta = geo.regularize_displacement(
        raw, wide_midface, pin,
        bend_weight=3.8, membrane_weight=0.09,
        cut_lips=True, cut_lids=True, cut_nostril=True,
        hard_zero_mask=upper_lid_protect | g["lower_lip"] | g["lower_lip_region"],
    )

    # 4. Gentle secondary compression-driven volume redistribution
    comp = compute_tangential_compression_per_vertex(p, delta, geo.tris)
    sec_raw = (np.clip(comp, 0.0, 0.16) * 0.0040 * sc * lift_scale * malar_dome)[:, None] * normals
    sec_bulge = geo.regularize_displacement(
        sec_raw, wide_midface, 0.25 + 1.5 * malar_dome,
        bend_weight=3.6, membrane_weight=0.10,
        cut_lips=True, cut_lids=True, cut_nostril=True,
        hard_zero_mask=upper_lid_protect | g["lower_lip"] | g["lower_lip_region"],
    )
    delta = (delta + sec_bulge) * lat_gate[:, None]
    # Smooth lateral infraorbital-zygomatic transition (below lower lash rim) so outer cheekbone is butter-smooth!
    lat_smooth_zone = side_ext & (y < llid[1] - 0.0025 * sc) & (y > corner[1] - 0.014 * sc)
    delta = _laplacian_smooth_zone(delta, geo, lat_smooth_zone, n_iters=12, alpha=0.55)
    delta = enforce_eyelid_contact_and_thickness(delta, p, geo.tris, g, side)
    delta = transfer_interior_surfaces(delta, geo, side=side)
    return delta


# ---------------------------------------------------------------------------
# 5b. GNM 383-Channel 4D-Scan Manifold Projector
# ---------------------------------------------------------------------------

class GNMManifoldProjector:
    """Projects anatomical soft-tissue targets onto GNM's learned 4D human expression manifold.

    Uses per-block energy normalization across GNM's `left_eye` (0..99), `right_eye` (100..199),
    and `lower_face` (200..349) PCA blocks so midface, orbital, nasal, and perioral targets
    land organically on real human facial scan geometry while preserving synchronized `Mouth`
    (teeth, gums, tongue, mouth_sock) deformations.
    """

    def __init__(self, expression_basis: np.ndarray, skin_mask: np.ndarray) -> None:
        self.eb_f32 = np.asarray(expression_basis, dtype=np.float32)  # (383, 17821, 3)
        self.n_verts = self.eb_f32.shape[1]
        self.skin_mask = np.asarray(skin_mask, dtype=bool)
        e_ch = np.sum(self.eb_f32[:350].astype(np.float64) ** 2, axis=(1, 2))
        self.lead_rel = np.empty(350, dtype=np.float64)
        self.lead_rel[0:100] = e_ch[0:100] / max(float(e_ch[0]), 1e-12)
        self.lead_rel[100:200] = e_ch[100:200] / max(float(e_ch[100]), 1e-12)
        self.lead_rel[200:350] = e_ch[200:350] / max(float(e_ch[200]), 1e-12)
        self._blk_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_block(self, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._blk_cache.get(key)
        if cached is not None:
            return cached
        ch_map = {
            "L": np.arange(0, 100),
            "R": np.arange(100, 200),
            "LR": np.arange(0, 200),
            "M": np.arange(200, 350),
            "LM": np.concatenate([np.arange(0, 100), np.arange(200, 350)]),
            "RM": np.concatenate([np.arange(100, 200), np.arange(200, 350)]),
            "ALL": np.arange(0, 350),
        }
        ch = ch_map[key]
        blk = self.eb_f32[ch]
        nz = np.flatnonzero(self.skin_mask & np.any(blk != 0.0, axis=(0, 2)))
        B_sub = np.ascontiguousarray(blk[:, nz, :].reshape(len(ch), -1))
        self._blk_cache[key] = (ch, nz, B_sub)
        return ch, nz, B_sub

    def project(
        self,
        target_delta: np.ndarray,
        fit_weight: np.ndarray,
        block_key: str,
        *,
        supp_weight: float = 0.06,
        reg_scale: float = 0.012,
        eps: float = 3.0e-3,
        include_mouth: bool = False,
    ) -> np.ndarray:
        """Solve ridge projection of `target_delta` onto GNM `expression_basis[block_key]`."""
        ch, nz, B_f32 = self._get_block(block_key)
        fw = np.clip(np.asarray(fit_weight, dtype=np.float64)[nz], 0.0, 4.0)
        w_tot = fw + float(supp_weight) * np.clip(1.0 - fw, 0.0, 1.0)
        w_fit3 = np.repeat(fw, 3).astype(np.float32)
        w_tot3 = np.repeat(w_tot, 3).astype(np.float32)
        T_sub = np.asarray(target_delta, dtype=np.float32)[nz].reshape(-1)

        A = ((B_f32 * w_tot3[None, :]) @ B_f32.T).astype(np.float64)
        diag_A = np.diag(A)
        is_l = ch < 100
        is_r = (ch >= 100) & (ch < 200)
        is_m = ch >= 200
        max_l = max(float(np.max(diag_A[is_l])) if np.any(is_l) else 1.0, 1e-12)
        max_r = max(float(np.max(diag_A[is_r])) if np.any(is_r) else 1.0, 1e-12)
        max_m = max(float(np.max(diag_A[is_m])) if np.any(is_m) else 1.0, 1e-12)

        lam = np.empty(len(ch), dtype=np.float64)
        for i, c in enumerate(ch):
            blk_max = max_l if c < 100 else (max_r if c < 200 else max_m)
            lam[i] = (float(reg_scale) * blk_max) / (self.lead_rel[c] + float(eps))
        A[np.diag_indices_from(A)] += lam

        rhs = ((B_f32 * w_fit3[None, :]) @ T_sub).astype(np.float64)
        alpha = sp_linalg.solve(A, rhs, assume_a="pos").astype(np.float32)

        out = np.zeros((self.n_verts, 3), dtype=np.float64)
        if include_mouth:
            # Reconstruct across all 17,821 vertices (synchronizing Mouth teeth/gums/tongue)
            out = np.tensordot(alpha, self.eb_f32[ch], axes=(0, 0)).astype(np.float64)
        else:
            out[nz] = (alpha @ B_f32).reshape(-1, 3).astype(np.float64)
        return out


# ---------------------------------------------------------------------------
# 6. Enhance ARKit Controls + Solve 7 Pose-Space Corrective Families (GNM-Coupled)
# ---------------------------------------------------------------------------

def _enforce_unilateral_isolation(
    delta: np.ndarray,
    pos: np.ndarray,
    groups: dict[str, np.ndarray],
    side: str,
) -> np.ndarray:
    """Partition-of-unity L/R gate: 0.5 at midline (seamless Left+Right=1.0), 0.0 beyond 4.4 mm opposite."""
    out = delta.copy()
    skin = groups["skin"]
    if side == "L":
        gate = _smoothstep_c2(-0.0044, 0.0044, pos[:, 0])
        gate[pos[:, 0] <= -0.0045] = 0.0
    elif side == "R":
        gate = _smoothstep_c2(0.0044, -0.0044, pos[:, 0])
        gate[pos[:, 0] >= 0.0045] = 0.0
    else:
        return out
    out[skin] *= gate[skin, None]
    return out


def build_anatomical_rig_enhancements(
    pos: np.ndarray,
    tris: np.ndarray,
    groups: dict[str, np.ndarray],
    base_arkit_deltas: dict[str, np.ndarray],
    joints: np.ndarray | None = None,
    *,
    expression_basis: np.ndarray | None = None,
    head_npz: Path = HEAD,
) -> dict[str, object]:
    """Build GNM-coupled character-adapted muscle fields, enhanced ARKit deltas, and PSD correctives.

    Operates directly on the generated character mesh (`pos`, 17821 native vertices)
    using GNM's 383-channel learned 4D human expression manifold (`expression_basis`)
    coupled with 11 geodesic anatomical muscle fields, curved nasolabial differential
    mechanics, volume-preserving cheek fat-pad displacement, cheek-eyelid coupling,
    LLSAN/LLS nasal-upper-lip coupling, and 7 Pose-Space Corrective families.
    """
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    lm = extract_anatomical_landmarks(p, t, groups, joints)
    geo = SurfaceGeodesicSystem(p, t, groups, lm)
    nlf_L = extract_nasolabial_trajectory(geo, "L")
    nlf_R = extract_nasolabial_trajectory(geo, "R")
    muscles = build_muscle_deformation_fields(p, t, groups, joints, geo=geo, nlf_L=nlf_L, nlf_R=nlf_R)

    if expression_basis is None:
        with np.load(head_npz, allow_pickle=False) as ref:
            expression_basis = ref["expression_basis"]
    gnm_proj = GNMManifoldProjector(expression_basis, groups["skin"])

    cheek_pad_L = _build_cheek_fatpad_delta(geo, nlf_L, "L", lift_scale=0.66, eyelid_couple=0.72)
    cheek_pad_R = _build_cheek_fatpad_delta(geo, nlf_R, "R", lift_scale=0.66, eyelid_couple=0.72)
    cheek_pad = {"L": cheek_pad_L, "R": cheek_pad_R}
    nlf_map = {"L": nlf_L, "R": nlf_R}

    normals = compute_vertex_normals(p, t)
    skin = groups["skin"]
    sc = lm.face_scale

    # --- A. Enhance Base ARKit Controls via GNM 4D-Scan Manifold + Subtle Anatomical Refinement ---
    enhanced: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.float64).copy() for k, v in base_arkit_deltas.items()
    }

    for side, sw in (("L", "Left"), ("R", "Right")):
        sgn = 1.0 if side == "L" else -1.0
        sword = "left" if side == "L" else "right"
        blk_em = "LM" if side == "L" else "RM"
        blk_e = "L" if side == "L" else "R"

        zm = muscles[f"zygomaticus_major_{side}"]
        zmin = muscles[f"zygomaticus_minor_{side}"]
        lls = muscles[f"levator_labii_superioris_{side}"]
        llsan = muscles[f"levator_labii_superioris_alaeque_nasi_{side}"]
        lao = muscles[f"levator_anguli_oris_{side}"]
        ris = muscles[f"risorius_{side}"]
        buc = muscles[f"buccinator_{side}"]
        oo = muscles[f"orbicularis_oculi_{side}"]
        dao = muscles[f"depressor_anguli_oris_{side}"]
        cpad = cheek_pad[side]
        nlf = nlf_map[side]
        corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
        llid = lm.lower_lid_mid_L if side == "L" else lm.lower_lid_mid_R
        ala = lm.ala_L if side == "L" else lm.ala_R
        sx = sgn * p[:, 0]
        pou_g = _smoothstep_c2(-0.0044, 0.0044, sx)
        lat_g = _smoothstep_c2(0.0, 0.0065 * sc, sx)

        # Smooth C2 paranasal nose-bridge attenuation (ZERO binary vertex-group cliff along nose_region!)
        nose_smooth_damp = 1.0 - 0.68 * (
            (1.0 - _smoothstep_c2(0.005 * sc, 0.018 * sc, np.abs(p[:, 0])))
            * _smoothstep_c2(lm.upper_lip_top[1] - 0.001 * sc, lm.nose_tip[1] + 0.005 * sc, p[:, 1])
        )

        # 1. mouthSmileLeft/Right:
        smile_target = (
            0.22 * enhanced[f"mouthSmile{sw}"]
            + 0.88 * zm.delta + 0.14 * zmin.delta + 0.12 * lao.delta + 0.16 * ris.delta + 0.18 * cpad
        )
        smile_fw = np.clip(
            1.5 * zm.influence_mask
            + 0.5 * zmin.influence_mask
            + 0.9 * ((groups["upper_lip_region"] | groups["lower_lip_region"]) & skin).astype(np.float64) * pou_g,
            0.0, 2.0,
        )
        smile_gnm = gnm_proj.project(
            smile_target, smile_fw, blk_em, supp_weight=0.06, reg_scale=0.009, include_mouth=True
        )
        smile_comb = smile_gnm.copy()
        smile_comb[skin] = (0.52 * smile_gnm[skin] + 0.48 * smile_target[skin]) * nose_smooth_damp[skin, None]
        y_canth = 0.5 * ((lm.inner_canthus_L if side == "L" else lm.inner_canthus_R)[1] + (lm.outer_canthus_L if side == "L" else lm.outer_canthus_R)[1])
        upper_orb_s = groups[f"{sword}_orbital_region"] & (p[:, 1] > y_canth - 0.0005)
        smile_comb[upper_orb_s] = 0.0
        smile_comb[~skin] = 0.55 * enhanced[f"mouthSmile{sw}"][~skin] + 0.45 * smile_gnm[~skin]
        # Maxillary upper teeth are rigidly anchored to the skull — never stretch upper teeth sideways on smile!
        if "upper_teeth_and_gums" in groups and "teeth" in groups:
            upper_teeth_rigid = groups["upper_teeth_and_gums"] & groups["teeth"]
            smile_comb[upper_teeth_rigid] = 0.0
            if "lower_teeth_and_gums" in groups:
                smile_comb[groups["lower_teeth_and_gums"] & groups["teeth"]] *= 0.25
        smile_comb = enforce_eyelid_contact_and_thickness(smile_comb, p, t, groups, side)
        smile_comb = enforce_dental_arch_clearance(smile_comb, p, t, groups, side=side)
        smile_comb = transfer_interior_surfaces(smile_comb, geo, side=side)
        enhanced[f"mouthSmile{sw}"] = _enforce_unilateral_isolation(smile_comb, p, groups, side)

        # 2. cheekSquintLeft/Right (AU6):
        cheek_target = 0.12 * enhanced[f"cheekSquint{sw}"] + 0.88 * cpad + 0.22 * oo.delta
        cheek_fw = np.clip(
            1.4 * (np.linalg.norm(cpad, axis=1) / max(float(np.linalg.norm(cpad, axis=1).max()), 1e-6))
            + 1.1 * oo.influence_mask,
            0.0, 2.0,
        )
        cheek_gnm = gnm_proj.project(
            cheek_target, cheek_fw, blk_em, supp_weight=0.08, reg_scale=0.011, include_mouth=False
        )
        cheek_comb = np.zeros_like(p)
        cheek_comb[skin] = (0.36 * cheek_gnm[skin] + 0.64 * cheek_target[skin]) * nose_smooth_damp[skin, None]
        cheek_comb[upper_orb_s] = 0.0
        cheek_comb = enforce_eyelid_contact_and_thickness(cheek_comb, p, t, groups, side)
        cheek_comb = transfer_interior_surfaces(cheek_comb, geo, side=side)
        enhanced[f"cheekSquint{sw}"] = _enforce_unilateral_isolation(cheek_comb, p, groups, side)

        # 3. eyeSquintLeft/Right (genuine globe-conforming Duchenne lower-lid rise + gentle upper-lid relaxation):
        eye_c_s = lm.eye_center_L if side == "L" else lm.eye_center_R
        in_c_s = lm.inner_canthus_L if side == "L" else lm.inner_canthus_R
        out_c_s = lm.outer_canthus_L if side == "L" else lm.outer_canthus_R
        u_lid_s = (sx - abs(in_c_s[0])) / max(abs(out_c_s[0] - in_c_s[0]), 0.015)
        ulid_arch_s = _smoothstep_c2(-0.02, 0.28, u_lid_s) * (1.0 - _smoothstep_c2(0.76, 1.06, u_lid_s))
        ulid_relax_w = (
            groups[f"{sword}_orbital_region"].astype(np.float64)
            * geo.exterior_skin.astype(np.float64)
            * _smoothstep_c2(y_canth + 0.0002, y_canth + 0.0025 * sc, p[:, 1])
            * (1.0 - _smoothstep_c2(y_canth + 0.0065 * sc, y_canth + 0.0130 * sc, p[:, 1]))
            * ulid_arch_s
            * lat_g
        )
        ulid_relax_delta = _spherical_eyelid_elevation(p, eye_c_s, ulid_relax_w, angle_rad=math.radians(-6.5), lateral_gather=0.0, sgn=sgn)
        eye_target = 0.96 * oo.delta + ulid_relax_delta
        eye_fw = np.clip(1.6 * np.maximum(oo.influence_mask, ulid_relax_w), 0.0, 2.0)
        eye_gnm = gnm_proj.project(
            eye_target, eye_fw, blk_e, supp_weight=0.10, reg_scale=0.009, include_mouth=False
        )
        eye_comb = np.zeros_like(p)
        # Wide 34mm smooth vertical decay down the cheek (eliminates diagonal cheekbone cutoff shelf!)
        orb_env = _smoothstep_c2(corner[1] - 0.004 * sc, llid[1] - 0.006 * sc, p[:, 1])
        eye_comb[skin] = (0.20 * eye_gnm[skin] + 0.80 * eye_target[skin]) * orb_env[skin, None]
        lat_smooth_e = geo.exterior_skin & (sx > 0.004) & (p[:, 1] < llid[1] - 0.0025 * sc) & (p[:, 1] > corner[1] - 0.004 * sc)
        eye_comb = _laplacian_smooth_zone(eye_comb, geo, lat_smooth_e, n_iters=12, alpha=0.55)
        eye_comb = enforce_eyelid_contact_and_thickness(eye_comb, p, t, groups, side)
        eye_comb = transfer_interior_surfaces(eye_comb, geo, side=side)
        enhanced[f"eyeSquint{sw}"] = _enforce_unilateral_isolation(eye_comb, p, groups, side)

        # 4. noseSneerLeft/Right (AU9 / LLSAN — unmistakable alar flare & paranasal compression):
        sneer_target = 0.16 * enhanced[f"noseSneer{sw}"] + 0.98 * llsan.delta + 0.18 * lls.delta
        sneer_fw = np.clip(1.7 * llsan.influence_mask + 0.6 * lls.influence_mask, 0.0, 2.0)
        sneer_gnm = gnm_proj.project(
            sneer_target, sneer_fw, blk_em, supp_weight=0.09, reg_scale=0.011, include_mouth=False
        )
        sneer_comb = enhanced[f"noseSneer{sw}"].copy()
        sneer_comb[skin] = 0.25 * sneer_gnm[skin] + 0.75 * sneer_target[skin]
        bridge_mask = groups["nose_region"] & (np.abs(p[:, 0]) < 0.0062 * sc) & (p[:, 1] > lm.nose_tip[1] - 0.005 * sc)
        bridge_damp = 1.0 - (1.0 - _smoothstep_c2(0.0052 * sc, 0.0105 * sc, np.abs(p[:, 0]))) * _smoothstep_c2(lm.nose_tip[1] - 0.006 * sc, lm.nose_tip[1] + 0.004 * sc, p[:, 1])
        sneer_comb[skin] *= bridge_damp[skin, None]
        sneer_comb[bridge_mask] = 0.0
        sneer_comb[groups["lower_lip"] & skin] *= 0.03
        sneer_comb[upper_orb_s] = 0.0
        sneer_comb = enforce_dental_arch_clearance(sneer_comb, p, t, groups, side=side)
        sneer_comb = transfer_interior_surfaces(sneer_comb, geo, side=side)
        enhanced[f"noseSneer{sw}"] = _enforce_unilateral_isolation(sneer_comb, p, groups, side)

        # 5. mouthUpperUpLeft/Right (AU10 / LLS + Zygomaticus Minor):
        up_target = 0.20 * enhanced[f"mouthUpperUp{sw}"] + 0.92 * lls.delta + 0.16 * zmin.delta + 0.12 * llsan.delta
        up_fw = np.clip(1.6 * lls.influence_mask + 0.8 * (groups["upper_lip_region"] & skin).astype(np.float64) * pou_g, 0.0, 2.0)
        up_gnm = gnm_proj.project(
            up_target, up_fw, "M", supp_weight=0.07, reg_scale=0.010, include_mouth=True
        )
        up_comb = enhanced[f"mouthUpperUp{sw}"].copy()
        up_comb[skin] = (0.35 * up_gnm[skin] + 0.65 * up_target[skin]) * (0.45 + 0.55 * nose_smooth_damp[skin, None])
        up_comb[groups["lower_lip"] & skin] *= 0.03
        up_comb[bridge_mask] = 0.0
        if "upper_teeth_and_gums" in groups and "teeth" in groups:
            up_comb[groups["upper_teeth_and_gums"] & groups["teeth"]] = 0.0
        up_comb = enforce_dental_arch_clearance(up_comb, p, t, groups, side=side)
        enhanced[f"mouthUpperUp{sw}"] = _enforce_unilateral_isolation(up_comb, p, groups, side)

        # 6. mouthFrownLeft/Right (AU15 / DAO):
        frown_target = 0.45 * enhanced[f"mouthFrown{sw}"] + 1.05 * dao.delta
        frown_fw = np.clip(1.6 * dao.influence_mask, 0.0, 2.0)
        frown_gnm = gnm_proj.project(
            frown_target, frown_fw, "M", supp_weight=0.06, reg_scale=0.009, include_mouth=True
        )
        frown_comb = enhanced[f"mouthFrown{sw}"].copy()
        frown_comb[skin] = 0.60 * frown_gnm[skin] + 0.40 * frown_target[skin]
        enhanced[f"mouthFrown{sw}"] = _enforce_unilateral_isolation(frown_comb, p, groups, side)

        # 7. mouthDimpleLeft/Right (AU14 / Buccinator) & mouthStretchLeft/Right (AU20 / Risorius):
        dimp_target = 0.45 * enhanced[f"mouthDimple{sw}"] + 0.72 * buc.delta + 0.20 * ris.delta
        dimp_gnm = gnm_proj.project(dimp_target, np.clip(1.4 * buc.influence_mask, 0.0, 2.0), "M", supp_weight=0.07, reg_scale=0.010)
        enhanced[f"mouthDimple{sw}"][skin] = 0.72 * dimp_gnm[skin] + 0.28 * dimp_target[skin]
        enhanced[f"mouthDimple{sw}"] = _enforce_unilateral_isolation(enhanced[f"mouthDimple{sw}"], p, groups, side)

        str_target = 0.50 * enhanced[f"mouthStretch{sw}"] + 0.72 * ris.delta + 0.18 * buc.delta
        str_gnm = gnm_proj.project(str_target, np.clip(1.4 * ris.influence_mask, 0.0, 2.0), "M", supp_weight=0.07, reg_scale=0.010)
        enhanced[f"mouthStretch{sw}"][skin] = 0.72 * str_gnm[skin] + 0.28 * str_target[skin]
        enhanced[f"mouthStretch{sw}"] = _enforce_unilateral_isolation(enhanced[f"mouthStretch{sw}"], p, groups, side)

        # 8. Expressive Brows via GNM eye blocks (soft fleshy corrugator pillows flanking X=0,
        # NO midline X=0 knife crack and NO flat upper-eyelid shelf!)
        brow_g = groups[f"{sword}_brow_region"] & geo.exterior_skin
        mid_brow_g = groups["middle_brow_region"] & geo.exterior_skin
        bd_m = (
            geo.geodesic_mask(brow_g | (mid_brow_g & (sx > -0.002)), 0.006 * sc, 0.030 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side="both")
            * pou_g
            * _smoothstep_c2(y_canth + 0.0055 * sc, y_canth + 0.0135 * sc, p[:, 1])
            * (1.0 - _smoothstep_c2(lm.nose_bridge_top[1] + 0.022 * sc, lm.nose_bridge_top[1] + 0.044 * sc, p[:, 1]))
        )
        med_corrug = bd_m * (1.0 - _smoothstep_c2(0.014 * sc, 0.032 * sc, sx))
        # Attenuate inward -X pull near |x| < 5mm so L+R form 2 fleshy pillows flanking X=0 instead of colliding!
        x_collide_guard = _smoothstep_c2(0.0045 * sc, 0.015 * sc, sx)
        corrug_pillow = _gauss(sx, 0.0085 * sc, 0.0055 * sc) * _gauss(p[:, 1], lm.nose_bridge_top[1] + 0.005 * sc, 0.008 * sc) * lat_g
        bd_t = np.zeros_like(p)
        bd_t[:, 0] = -sgn * (0.0030 * bd_m + 0.0012 * med_corrug) * sc * x_collide_guard
        bd_t[:, 1] = -(0.0042 * bd_m + 0.0014 * med_corrug) * sc
        bd_t[:, 2] = (0.0006 * bd_m + 0.0012 * corrug_pillow) * sc
        bd_gnm = gnm_proj.project(bd_t, np.clip(1.6 * bd_m, 0.0, 2.0), blk_e, supp_weight=0.08, reg_scale=0.007)
        bd_comb = np.zeros_like(p)
        bd_comb[skin] = (0.42 * bd_gnm[skin] + 0.58 * bd_t[skin]) * (bd_m[skin, None] > 0.005)
        enhanced[f"browDown{sw}"] = _enforce_unilateral_isolation(bd_comb, p, groups, side)

        # Start brow lift strictly above upper tarsal crease (+6.5 mm above canthal line) so
        # brow raise NEVER stretches the painted eyeliner/eyelash-root strip into a smoky grey band!
        bo_m = geo.geodesic_mask((brow_g & (sx > 0.015 * sc)), 0.005 * sc, 0.032 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side=side) * lat_g * _smoothstep_c2(y_canth + 0.0065 * sc, y_canth + 0.0155 * sc, p[:, 1])
        bo_t = np.zeros_like(p)
        bo_t[:, 1] = 0.0044 * sc * bo_m
        bo_gnm = gnm_proj.project(bo_t, np.clip(1.6 * bo_m, 0.0, 2.0), blk_e, supp_weight=0.08, reg_scale=0.007)
        bo_comb = np.zeros_like(p)
        bo_comb[skin] = (0.55 * bo_gnm[skin] + 0.45 * bo_t[skin]) * (bo_m[skin, None] > 0.005)
        enhanced[f"browOuterUp{sw}"] = _enforce_unilateral_isolation(bo_comb, p, groups, side)

    # Midline browInnerUp (medial frontalis: +4.2 mm lift strictly above tarsal crease, zero lash stretching!)
    y_canth_mid = 0.5 * (lm.inner_canthus_L[1] + lm.inner_canthus_R[1])
    bi_seed = (groups["middle_brow_region"] | ((groups["left_brow_region"] | groups["right_brow_region"]) & (np.abs(p[:, 0]) < 0.032 * sc))) & geo.exterior_skin
    bi_m = geo.geodesic_mask(bi_seed, 0.006 * sc, 0.030 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side="both") * _smoothstep_c2(y_canth_mid + 0.0065 * sc, y_canth_mid + 0.0155 * sc, p[:, 1]) * (1.0 - _smoothstep_c2(0.016 * sc, 0.044 * sc, np.abs(p[:, 0])))
    bi_t = np.zeros_like(p)
    bi_t[:, 1] = 0.0042 * sc * bi_m
    bi_gnm = gnm_proj.project(bi_t, np.clip(1.6 * bi_m, 0.0, 2.0), "LR", supp_weight=0.08, reg_scale=0.007)
    bi_comb = np.zeros_like(p)
    bi_comb[skin] = (0.55 * bi_gnm[skin] + 0.45 * bi_t[skin]) * (bi_m[skin, None] > 0.005)
    enhanced["browInnerUp"] = bi_comb

    # Midline Orbicularis Oris (mouthPucker) & Mentalis (mouthShrugLower) via GNM
    puck_t = 0.65 * enhanced["mouthPucker"] + 0.45 * muscles["orbicularis_oris"].delta
    puck_g = gnm_proj.project(puck_t, np.clip(1.4 * muscles["orbicularis_oris"].influence_mask, 0.0, 2.0), "M", supp_weight=0.07, reg_scale=0.010)
    enhanced["mouthPucker"][skin] = 0.75 * puck_g[skin] + 0.25 * puck_t[skin]

    ment_t = 0.45 * enhanced["mouthShrugLower"] + 0.95 * muscles["mentalis"].delta
    ment_g = gnm_proj.project(ment_t, np.clip(1.6 * muscles["mentalis"].influence_mask, 0.0, 2.0), "M", supp_weight=0.06, reg_scale=0.009)
    enhanced["mouthShrugLower"][skin] = 0.62 * ment_g[skin] + 0.38 * ment_t[skin]

    # --- B. Solve Clean Residual Pose-Space Correctives (PSD) ---
    # Project ONLY the localized corrective increment (NEVER `add_pose`) so jawOpen never shrinks!
    def _additive(pose: dict[str, float]) -> np.ndarray:
        acc = np.zeros_like(p)
        for ctrl, w in pose.items():
            if ctrl in enhanced:
                acc += float(w) * enhanced[ctrl]
        return acc

    psd_deltas: dict[str, np.ndarray] = {}
    for spec in POSE_CORRECTIVE_SPECS:
        add_pose = _additive(spec.target_pose)
        side = spec.side

        if spec.family == "smile_cheek_squint":
            sgn = 1.0 if side == "L" else -1.0
            sword = "left" if side == "L" else "right"
            nlf = nlf_map[side]
            corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
            llid = lm.lower_lid_mid_L if side == "L" else lm.lower_lid_mid_R
            eye_c = lm.eye_center_L if side == "L" else lm.eye_center_R
            in_c = lm.inner_canthus_L if side == "L" else lm.inner_canthus_R
            out_c = lm.outer_canthus_L if side == "L" else lm.outer_canthus_R
            y_canth = 0.5 * (in_c[1] + out_c[1])
            d_nlf = nlf.signed_dist_m
            sx = sgn * p[:, 0]
            pou_g = _smoothstep_c2(-0.0044, 0.0044, sx)
            lat_g = _smoothstep_c2(0.001, 0.007 * sc, sx)
            u_lid = (sx - abs(in_c[0])) / max(abs(out_c[0] - in_c[0]), 0.015)
            upper_med_s = groups[f"{sword}_orbital_region"] & (p[:, 1] > y_canth + 0.0004) & (u_lid < 0.48)
            nlf_mid = nlf.curve_points[len(nlf.curve_points) // 2]
            sh_c = np.array([sgn * (abs(nlf_mid[0]) + 0.012 * sc), nlf_mid[1] + 0.006 * sc, nlf_mid[2] - 0.002 * sc])
            lat_sh = (
                _smoothstep_c2(-0.0025 * sc, 0.0115 * sc, d_nlf)
                * np.exp(-0.5 * (np.linalg.norm(p - sh_c[None, :], axis=1) / (0.023 * sc)) ** 2)
                * _smoothstep_c2(corner[1] - 0.008 * sc, corner[1] + 0.009 * sc, p[:, 1])
                * lat_g
            )
            malar = lm.malar_L if side == "L" else lm.malar_R
            malar_dome = np.exp(-0.5 * (np.linalg.norm(p - malar[None, :], axis=1) / (0.026 * sc)) ** 2) * lat_g * (1.0 - _smoothstep_c2(llid[1] - 0.012 * sc, llid[1] - 0.002 * sc, p[:, 1]))
            corner_env = geo.geodesic_mask(_nearest_skin_seed(p, geo.exterior_skin, corner, 0.007 * sc), 0.004 * sc, 0.024 * sc, cut_lips=False, cut_lids=True, cut_nostril=True, side="both") * lat_g
            ul_smooth = (groups["upper_lip"] | groups["upper_lip_region"]).astype(np.float64) * (1.0 - _smoothstep_c2(0.017 * sc, 0.026 * sc, np.abs(p[:, 0]))) * (1.0 - _smoothstep_c2((lm.ala_L if side == "L" else lm.ala_R)[1] - 0.005 * sc, (lm.ala_L if side == "L" else lm.ala_R)[1] + 0.002 * sc, p[:, 1]))

            corr_raw = np.zeros_like(p)
            # Relieve excess additive cheek stacking while sculpting broad rounded malar apple,
            # smooth non-dipping upper lip gliding cleanly OVER upper teeth, and warm Duchenne lower-lid lift!
            corr_raw -= 0.28 * cheek_pad[side]
            corr_raw += (0.0006 * sc * lat_sh + 0.0005 * sc * malar_dome)[:, None] * normals
            corr_raw[:, 1] += (0.0003 * corner_env + 0.0006 * ul_smooth) * sc
            corr_raw[:, 0] += sgn * 0.0005 * sc * corner_env
            corr_raw[:, 2] += (-0.0007 * corner_env + 0.0006 * ul_smooth) * sc
            lower_orb = groups[f"{sword}_orbital_region"] & geo.exterior_skin & (p[:, 1] < y_canth - 0.0005)
            near_rim_c = np.exp(-0.5 * ((p[:, 1] - llid[1]) / (0.0065 * sc)) ** 2)
            lid_arch_rim_c = _smoothstep_c2(-0.18, 0.24, u_lid) * (1.0 - _smoothstep_c2(0.76, 1.22, u_lid))
            wide_infra_c = np.exp(-0.5 * (((sx - abs(eye_c[0])) / (0.023 * sc)) ** 2 + ((p[:, 1] - (llid[1] - 0.009 * sc)) / (0.018 * sc)) ** 2)) * lat_g
            smooth_arch_c = near_rim_c * lid_arch_rim_c + (1.0 - near_rim_c) * wide_infra_c
            m_lid_c = geo.geodesic_mask(lower_orb, 0.004 * sc, 0.028 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side=side) * (1.0 - _smoothstep_c2(y_canth - 0.0012 * sc, y_canth + 0.0012 * sc, p[:, 1])) * lat_g
            corr_raw += _spherical_eyelid_elevation(p, eye_c, m_lid_c * (0.20 + 0.80 * smooth_arch_c), angle_rad=math.radians(3.4), lateral_gather=math.radians(0.8), sgn=sgn)
            pretarsal_c = _gauss(p[:, 1], llid[1] - 0.0046 * sc, 0.0040 * sc) * _smoothstep_c2(llid[1] - 0.0008 * sc, llid[1] - 0.0030 * sc, p[:, 1]) * lid_arch_rim_c
            corr_raw += (0.0007 * sc * m_lid_c * pretarsal_c)[:, None] * normals

            upper_orb_all = groups[f"{sword}_orbital_region"] & (p[:, 1] > y_canth + 0.0004)
            wide_m = geo.exterior_skin & (sx > -0.020 * sc) & (p[:, 1] > corner[1] - 0.018 * sc) & (p[:, 1] < y_canth + 0.006 * sc)
            corr_smooth = geo.regularize_displacement(
                corr_raw, wide_m, 0.16 + 1.8 * np.maximum(malar_dome, np.maximum(corner_env, np.maximum(m_lid_c, ul_smooth))),
                bend_weight=3.4, membrane_weight=0.08, cut_lips=False, cut_lids=True, cut_nostril=True,
                hard_zero_mask=upper_orb_all,
            )
            lat_sm_c = geo.exterior_skin & (sx > 0.004) & (p[:, 1] < llid[1] - 0.0025 * sc) & (p[:, 1] > corner[1] - 0.010 * sc)
            corr_smooth = _laplacian_smooth_zone(corr_smooth, geo, lat_sm_c, n_iters=10, alpha=0.55)
            corr_smooth[upper_orb_all] = 0.0
            desired = enforce_eyelid_contact_and_thickness(add_pose + corr_smooth, p, t, groups, side)
            desired = enforce_dental_arch_clearance(desired, p, t, groups, side=side)
            desired = transfer_interior_surfaces(desired, geo, side=side)
            residual = _enforce_unilateral_isolation(desired - add_pose, p, groups, side)

        elif spec.family == "smile_jaw_open":
            sgn = 1.0 if side == "L" else -1.0
            corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
            ala = lm.ala_L if side == "L" else lm.ala_R
            malar = lm.malar_L if side == "L" else lm.malar_R
            sx = sgn * p[:, 0]
            pou_g = _smoothstep_c2(-0.0044, 0.0044, sx)
            lat_g = _smoothstep_c2(0.002, 0.010 * sc, sx)
            corner_env = geo.geodesic_mask(
                _nearest_skin_seed(p, geo.exterior_skin, corner, 0.008 * sc),
                0.005 * sc, 0.028 * sc, cut_lips=False, cut_lids=True, cut_nostril=True, side="both",
            ) * lat_g
            chin_protect = (groups["chin_region"] | (groups["lower_lip"] & (np.abs(p[:, 0]) < 0.012 * sc)))
            corner_env[chin_protect] = 0.0
            # Counteract jawOpen's -4.9mm Y and -3.2mm Z drag on upper lip so it glides cleanly OVER
            # the front of the upper incisors right at the gumline (ZERO teeth/gum clipping!)
            ul_taut = (
                (groups["upper_lip"] | groups["upper_lip_region"]).astype(np.float64)
                * (1.0 - _smoothstep_c2(0.018 * sc, 0.028 * sc, np.abs(p[:, 0])))
                * (1.0 - _smoothstep_c2(ala[1] - 0.004 * sc, ala[1] + 0.004 * sc, p[:, 1]))
            )
            ul_mid_flat = (
                (groups["upper_lip"] | groups["upper_lip_region"]).astype(np.float64)
                * np.exp(-0.5 * (p[:, 0] / (0.012 * sc)) ** 2)
                * (1.0 - _smoothstep_c2(ala[1] - 0.005 * sc, ala[1] + 0.002 * sc, p[:, 1]))
            )
            # Keep inner-lower upper-lip mucosal border tucked sleekly BEHIND and level with the
            # outer peach vermilion lip rim (NEVER tilting upward like an awning shelf exposing
            # dark terracotta inner mucosa above the white upper incisors!)
            ul_inner_rim = (
                (groups["upper_lip"] | groups["mouth_sock"]).astype(np.float64)
                * _smoothstep_c2(lm.mouth_center[1] + 0.003 * sc, lm.mouth_center[1] - 0.002 * sc, p[:, 1])
                * _smoothstep_c2(lm.mouth_center[2] - 0.0005 * sc, lm.mouth_center[2] - 0.005 * sc, p[:, 2])
                * (1.0 - _smoothstep_c2(0.020 * sc, 0.028 * sc, np.abs(p[:, 0])))
            )
            # Outer peach vermilion crest: hug sleekly toward upper teeth (-Z) so there is zero visor overhang!
            ul_outer_crest = (
                groups["upper_lip"].astype(np.float64)
                * _smoothstep_c2(lm.mouth_center[2] - 0.004 * sc, lm.mouth_center[2] + 0.001 * sc, p[:, 2])
                * (1.0 - _smoothstep_c2(0.018 * sc, 0.026 * sc, np.abs(p[:, 0])))
            )
            # Pointed crescent corner taper: pull lower-lip outer corner crisply up to meet lifted commissure!
            ll_corner_up = (
                (groups["lower_lip"] | groups["lower_lip_region"]).astype(np.float64)
                * _smoothstep_c2(abs(corner[0]) - 0.012 * sc, abs(corner[0]) - 0.001 * sc, sx)
                * corner_env
            )

            corr_raw = np.zeros_like(p)
            # Radiant wide pointed-crescent open smile with sleek, visor-free upper lip hugging teeth
            corr_raw[:, 0] += sgn * 0.0028 * sc * corner_env
            corr_raw[:, 1] += (0.0036 * corner_env + 0.0018 * ul_taut + 0.0020 * ul_mid_flat + 0.0030 * ll_corner_up) * sc
            corr_raw[:, 2] += (-0.0026 * corner_env + 0.0006 * ul_taut - 0.0012 * ul_outer_crest) * sc
            mid_chk = np.exp(-0.5 * (np.linalg.norm(p - np.array([sgn * (abs(corner[0]) + 0.016 * sc), 0.5 * (corner[1] + malar[1]), corner[2] - 0.008 * sc])[None, :], axis=1) / (0.024 * sc)) ** 2) * lat_g
            corr_raw += (0.0005 * sc * mid_chk)[:, None] * normals

            wide_m = geo.exterior_skin & (sx > -0.022 * sc) & (p[:, 1] > lm.chin_center[1] + 0.004 * sc) & (p[:, 1] < malar[1] + 0.014 * sc)
            corr_smooth = geo.regularize_displacement(
                corr_raw, wide_m, 0.22 + 2.0 * np.maximum(np.maximum(corner_env, mid_chk), np.maximum(ul_taut, np.maximum(ul_mid_flat, np.maximum(ll_corner_up, ul_outer_crest)))),
                bend_weight=2.4, membrane_weight=0.06, cut_lips=False, cut_lids=True, cut_nostril=True,
                hard_zero_mask=chin_protect,
            )
            # Tuck inner mucosal rim gently downward-posteriorly behind the peach outer vermilion so
            # ZERO dark terracotta underside faces the camera!
            corr_smooth[:, 1] -= 0.0010 * sc * ul_inner_rim
            corr_smooth[:, 2] -= 0.0006 * sc * ul_inner_rim
            desired = enforce_dental_arch_clearance(add_pose + corr_smooth, p, t, groups, side=side)
            corr_final = desired - add_pose
            corr_final[chin_protect] = 0.0
            residual = _enforce_unilateral_isolation(corr_final, p, groups, side)

        elif spec.family == "smile_upper_lip_raise":
            sgn = 1.0 if side == "L" else -1.0
            ala = lm.ala_L if side == "L" else lm.ala_R
            corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
            sx = sgn * p[:, 0]
            pou_g = _smoothstep_c2(-0.0044, 0.0044, sx)
            lat_g = _smoothstep_c2(0.002, 0.009 * sc, sx)
            # Gently flatten upper-lip arch at the gumline while preserving +Z anterior dental clearance!
            ul_mid = (
                (groups["upper_lip"] | groups["upper_lip_region"]).astype(np.float64)
                * np.exp(-0.5 * (p[:, 0] / (0.012 * sc)) ** 2)
                * (1.0 - _smoothstep_c2(ala[1] - 0.004 * sc, ala[1] + 0.003 * sc, p[:, 1]))
            )
            ul_env = (
                (groups["upper_lip"] | groups["upper_lip_region"]).astype(np.float64)
                * (1.0 - _smoothstep_c2(0.018 * sc, 0.028 * sc, np.abs(p[:, 0])))
                * (1.0 - _smoothstep_c2(ala[1] - 0.003 * sc, ala[1] + 0.005 * sc, p[:, 1]))
            )
            ul_can_damp = (
                (groups["upper_lip"] | groups["upper_lip_region"]).astype(np.float64)
                * _gauss(sx, abs(corner[0]) * 0.55, 0.008 * sc)
                * lat_g
            )
            ala_env = _gauss(p[:, 1], ala[1], 0.007 * sc) * _gauss(sx, abs(ala[0]), 0.006 * sc) * lat_g

            corr_raw = np.zeros_like(p)
            corr_raw[:, 1] += (0.0005 * ul_mid - 0.0014 * ul_can_damp + 0.0004 * ala_env) * sc
            corr_raw[:, 2] += (0.0004 * ul_env) * sc
            corr_raw[:, 0] += sgn * (0.0005 * ala_env) * sc
            wide_m = geo.exterior_skin & (sx > -0.022 * sc) & (p[:, 1] > lm.mouth_center[1] - 0.003 * sc) & (p[:, 1] < ala[1] + 0.018 * sc)
            corr_smooth = geo.regularize_displacement(
                corr_raw, wide_m, 0.22 + 2.0 * np.maximum(np.maximum(ul_mid, ul_env), np.maximum(ala_env, ul_can_damp)),
                bend_weight=2.4, membrane_weight=0.06, cut_lips=True, cut_lids=True, cut_nostril=True,
                hard_zero_mask=groups["lower_lip"] | groups["lower_lip_region"],
            )
            desired = enforce_dental_arch_clearance(add_pose + corr_smooth, p, t, groups, side=side)
            desired = transfer_interior_surfaces(desired, geo, side=side)
            residual = _enforce_unilateral_isolation(desired - add_pose, p, groups, side)

        elif spec.family == "laughter_nasal_compression":
            sgn = 1.0 if side == "L" else -1.0
            sword = "left" if side == "L" else "right"
            ala = lm.ala_L if side == "L" else lm.ala_R
            corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
            llid = lm.lower_lid_mid_L if side == "L" else lm.lower_lid_mid_R
            eye_c = lm.eye_center_L if side == "L" else lm.eye_center_R
            in_c = lm.inner_canthus_L if side == "L" else lm.inner_canthus_R
            out_c = lm.outer_canthus_L if side == "L" else lm.outer_canthus_R
            y_canth = 0.5 * (in_c[1] + out_c[1])
            sx = sgn * p[:, 0]
            pou_g = _smoothstep_c2(-0.0044, 0.0044, sx)
            lat_g = _smoothstep_c2(0.0015, 0.007 * sc, sx)
            u_lid = (sx - abs(in_c[0])) / max(abs(out_c[0] - in_c[0]), 0.015)

            paranasal = _gauss(p[:, 1], ala[1] + 0.011 * sc, 0.010 * sc) * _smoothstep_c2(0.006 * sc, 0.011 * sc, sx) * (1.0 - _smoothstep_c2(0.022 * sc, 0.032 * sc, sx))
            ala_flare = _gauss(p[:, 1], ala[1], 0.007 * sc) * _gauss(sx, abs(ala[0]), 0.006 * sc) * lat_g
            ul_env_l = (groups["upper_lip"] | groups["upper_lip_region"]).astype(np.float64) * (1.0 - _smoothstep_c2(0.018 * sc, 0.028 * sc, np.abs(p[:, 0]))) * (1.0 - _smoothstep_c2(ala[1] - 0.004 * sc, ala[1] + 0.003 * sc, p[:, 1]))
            ul_can_damp_l = (groups["upper_lip"] | groups["upper_lip_region"]).astype(np.float64) * _gauss(sx, abs(corner[0]) * 0.55, 0.008 * sc) * lat_g
            subnasale = _gauss(p[:, 1], ala[1] - 0.004 * sc, 0.0055 * sc) * np.exp(-0.5 * (p[:, 0] / (0.0085 * sc)) ** 2)

            corr_raw = np.zeros_like(p)
            corr_raw[:, 0] += sgn * (0.0008 * ala_flare - 0.0008 * paranasal) * sc
            corr_raw[:, 1] += (0.0007 * paranasal + 0.0003 * ala_flare - 0.0018 * ul_can_damp_l - 0.0006 * subnasale) * sc
            corr_raw[:, 2] += (0.0002 * ul_env_l - 0.0004 * subnasale) * sc
            corr_raw += (0.0006 * sc * paranasal)[:, None] * normals
            # Warm joyful Duchenne crescent squint during full laughter (tear-trough-free!)
            lower_orb = groups[f"{sword}_orbital_region"] & geo.exterior_skin & (p[:, 1] < y_canth - 0.0005)
            near_rim_l = np.exp(-0.5 * ((p[:, 1] - llid[1]) / (0.0065 * sc)) ** 2)
            lid_arch_rim_l = _smoothstep_c2(-0.18, 0.24, u_lid) * (1.0 - _smoothstep_c2(0.76, 1.22, u_lid))
            wide_infra_l = np.exp(-0.5 * (((sx - abs(eye_c[0])) / (0.023 * sc)) ** 2 + ((p[:, 1] - (llid[1] - 0.009 * sc)) / (0.018 * sc)) ** 2)) * lat_g
            smooth_arch_l = near_rim_l * lid_arch_rim_l + (1.0 - near_rim_l) * wide_infra_l
            m_lid_l = geo.geodesic_mask(lower_orb, 0.004 * sc, 0.028 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side=side) * (1.0 - _smoothstep_c2(y_canth - 0.0012 * sc, y_canth + 0.0012 * sc, p[:, 1])) * lat_g
            corr_raw += _spherical_eyelid_elevation(p, eye_c, m_lid_l * (0.20 + 0.80 * smooth_arch_l), angle_rad=math.radians(3.6), lateral_gather=math.radians(0.8), sgn=sgn)
            ulid_l = groups[f"{sword}_orbital_region"].astype(np.float64) * geo.exterior_skin.astype(np.float64) * _smoothstep_c2(y_canth + 0.0002, y_canth + 0.0025 * sc, p[:, 1]) * (1.0 - _smoothstep_c2(y_canth + 0.0065 * sc, y_canth + 0.0130 * sc, p[:, 1])) * lid_arch_rim_l * lat_g
            corr_raw += _spherical_eyelid_elevation(p, eye_c, ulid_l, angle_rad=math.radians(-3.2), lateral_gather=0.0, sgn=sgn)

            bridge_mask = groups["nose_region"] & (np.abs(p[:, 0]) < 0.0062 * sc) & (p[:, 1] > lm.nose_tip[1] - 0.003 * sc)
            wide_m = geo.exterior_skin & (sx > -0.022 * sc) & (p[:, 1] > lm.mouth_center[1] - 0.010 * sc) & (p[:, 1] < y_canth + 0.012 * sc)
            corr_smooth = geo.regularize_displacement(
                corr_raw, wide_m, 0.16 + 1.9 * np.maximum(np.maximum(paranasal, ala_flare), np.maximum(np.maximum(ul_env_l, ul_can_damp_l), np.maximum(m_lid_l, ulid_l))),
                bend_weight=3.2, membrane_weight=0.08, cut_lips=True, cut_lids=True, cut_nostril=True,
                hard_zero_mask=bridge_mask | groups["lower_lip"] | groups["chin_region"],
            )
            corr_smooth[bridge_mask] = 0.0
            desired = enforce_eyelid_contact_and_thickness(add_pose + corr_smooth, p, t, groups, side)
            desired = enforce_dental_arch_clearance(desired, p, t, groups, side=side)
            desired = transfer_interior_surfaces(desired, geo, side=side)
            residual = _enforce_unilateral_isolation(desired - add_pose, p, groups, side)

        elif spec.family == "sneer_upper_lip_raise":
            sgn = 1.0 if side == "L" else -1.0
            ala = lm.ala_L if side == "L" else lm.ala_R
            sx = sgn * p[:, 0]
            pou_g = _smoothstep_c2(-0.0044, 0.0044, sx)
            lat_g = _smoothstep_c2(0.0015, 0.0065 * sc, sx)
            bridge_hard = groups["nose_region"] & (np.abs(p[:, 0]) < 0.0062 * sc) & (p[:, 1] > lm.nose_tip[1] - 0.005 * sc)
            # Crisp trapezoidal LLS/LLSAN sneer arch cleanly revealing upper incisors + flared lateral alae!
            canine_arch = (
                (1.00 * np.exp(-0.5 * (p[:, 0] / (0.013 * sc)) ** 2) + 0.55 * _gauss(sx, abs(ala[0]) * 0.72, 0.0085 * sc))
                * _gauss(p[:, 1], lm.upper_lip_top[1] + 0.001 * sc, 0.010 * sc)
            )
            ala_rim = _gauss(p[:, 1], ala[1], 0.0070 * sc) * _gauss(sx, abs(ala[0]), 0.0060 * sc) * lat_g
            sidewall = _gauss(p[:, 1], ala[1] + 0.013 * sc, 0.011 * sc) * _smoothstep_c2(0.0058 * sc, 0.0102 * sc, sx) * (1.0 - _smoothstep_c2(0.022 * sc, 0.032 * sc, sx))

            corr_raw = np.zeros_like(p)
            corr_raw[:, 0] += sgn * (0.0014 * ala_rim - 0.0014 * sidewall) * sc
            corr_raw[:, 1] += (0.0004 * ala_rim + 0.0038 * canine_arch + 0.0016 * sidewall) * sc
            corr_raw[:, 2] += (0.0016 * canine_arch + 0.0007 * ala_rim) * sc
            corr_raw += (0.0016 * sc * sidewall)[:, None] * normals

            wide_m = geo.exterior_skin & (sx > -0.020 * sc) & (p[:, 1] > lm.mouth_center[1] - 0.003 * sc) & (p[:, 1] < ala[1] + 0.026 * sc)
            corr_smooth = geo.regularize_displacement(
                corr_raw, wide_m, 0.22 + 2.0 * np.maximum(canine_arch, np.maximum(ala_rim, sidewall)),
                bend_weight=1.9, membrane_weight=0.05, cut_lips=True, cut_lids=True, cut_nostril=True,
                hard_zero_mask=groups["lower_lip"] | groups["lower_lip_region"] | bridge_hard,
            )
            corr_smooth[bridge_hard] = 0.0
            desired = enforce_dental_arch_clearance(add_pose + corr_smooth, p, t, groups, side=side)
            desired = transfer_interior_surfaces(desired, geo, side=side)
            residual = _enforce_unilateral_isolation(desired - add_pose, p, groups, side)

        elif spec.family == "frown_chin_compression":
            ax = np.abs(p[:, 0])
            # Crisp anatomical labiomental sulcus + plump rounded central lower-lip pout + delicate downturned corners
            labiomental_y = 0.52 * lm.lower_lip_bot[1] + 0.48 * lm.chin_center[1] + 0.0035 * sc
            sulcus = _gauss(p[:, 1], labiomental_y, 0.0034 * sc) * (1.0 - _smoothstep_c2(0.014 * sc, 0.024 * sc, ax))
            chin_pad = _gauss(p[:, 1], lm.chin_center[1] + 0.001 * sc, 0.0070 * sc) * (1.0 - _smoothstep_c2(0.010 * sc, 0.018 * sc, ax))
            ll_pout = groups["lower_lip"].astype(np.float64) * np.exp(-0.5 * (p[:, 0] / (0.011 * sc)) ** 2)
            cnr_down = _gauss(ax, abs(lm.mouth_corner_L[0]), 0.007 * sc) * _gauss(p[:, 1], lm.mouth_corner_L[1], 0.008 * sc)
            corr_raw = np.zeros_like(p)
            corr_raw += (-0.0022 * sc * sulcus + 0.0025 * sc * chin_pad + 0.0013 * sc * ll_pout)[:, None] * normals
            corr_raw[:, 1] += (0.0025 * chin_pad + 0.0009 * ll_pout - 0.0011 * cnr_down) * sc
            active = (sulcus > 0.01) | (chin_pad > 0.01) | (ll_pout > 0.05) | (cnr_down > 0.02)
            corr_smooth = geo.regularize_displacement(
                corr_raw, active, 0.22 + 2.0 * np.maximum(np.maximum(sulcus, chin_pad), np.maximum(ll_pout, cnr_down)),
                bend_weight=1.7, membrane_weight=0.05, cut_lips=True, cut_lids=True, cut_nostril=True,
                hard_zero_mask=groups["upper_lip"] | groups["upper_lip_region"],
            )
            residual = corr_smooth

        elif spec.family == "asymmetric_smile_cheek":
            sgn = 1.0 if side == "L" else -1.0
            sword = "left" if side == "L" else "right"
            corner = lm.mouth_corner_L if side == "L" else lm.mouth_corner_R
            llid = lm.lower_lid_mid_L if side == "L" else lm.lower_lid_mid_R
            eye_c = lm.eye_center_L if side == "L" else lm.eye_center_R
            in_c = lm.inner_canthus_L if side == "L" else lm.inner_canthus_R
            out_c = lm.outer_canthus_L if side == "L" else lm.outer_canthus_R
            y_canth = 0.5 * (in_c[1] + out_c[1])
            sx = sgn * p[:, 0]
            u_lid = (sx - abs(in_c[0])) / max(abs(out_c[0] - in_c[0]), 0.015)
            upper_med_s = groups[f"{sword}_orbital_region"] & (p[:, 1] > y_canth + 0.0004)
            # Broad, fluid S-curve philtrum shift across X=0 + soft cheek dimple tuck beside active corner
            philtrum = (
                _gauss(p[:, 0], sgn * 0.002 * sc, 0.018 * sc)
                * _gauss(p[:, 1], lm.mouth_center[1] + 0.002 * sc, 0.013 * sc)
                * (1.0 - _smoothstep_c2(0.020 * sc, 0.036 * sc, np.abs(p[:, 0])))
            )
            lat_g = _smoothstep_c2(0.0, 0.007 * sc, sx)
            corner_lift = _gauss(sx, abs(corner[0]), 0.011 * sc) * _gauss(p[:, 1], corner[1], 0.011 * sc) * lat_g
            dimple_tuck = _gauss(sx, abs(corner[0]) + 0.006 * sc, 0.0055 * sc) * _gauss(p[:, 1], corner[1] + 0.003 * sc, 0.0055 * sc) * lat_g
            lower_orb = groups[f"{sword}_orbital_region"] & geo.exterior_skin & (p[:, 1] < y_canth - 0.0005)
            near_rim_a = np.exp(-0.5 * ((p[:, 1] - llid[1]) / (0.0065 * sc)) ** 2)
            lid_arch_rim_a = _smoothstep_c2(-0.18, 0.24, u_lid) * (1.0 - _smoothstep_c2(0.76, 1.22, u_lid))
            wide_infra_a = np.exp(-0.5 * (((sx - abs(eye_c[0])) / (0.023 * sc)) ** 2 + ((p[:, 1] - (llid[1] - 0.009 * sc)) / (0.018 * sc)) ** 2)) * lat_g
            smooth_arch_a = near_rim_a * lid_arch_rim_a + (1.0 - near_rim_a) * wide_infra_a
            m_lid_a = geo.geodesic_mask(lower_orb, 0.004 * sc, 0.028 * sc, cut_lips=True, cut_lids=True, cut_nostril=True, side=side) * (1.0 - _smoothstep_c2(y_canth - 0.0012 * sc, y_canth + 0.0012 * sc, p[:, 1])) * lat_g

            corr_raw = np.zeros_like(p)
            corr_raw[:, 0] += sgn * (0.0020 * philtrum + 0.0008 * corner_lift) * sc
            corr_raw[:, 1] += (0.0008 * corner_lift + 0.0004 * philtrum) * sc
            corr_raw[:, 2] += (-0.0010 * corner_lift) * sc
            corr_raw += (-0.0010 * sc * dimple_tuck)[:, None] * normals
            # Seal upper & lower lip smoothly together across active smirk (ZERO diagonal teeth slit!)
            ll_follow = (groups["lower_lip"] | groups["lower_lip_region"]).astype(np.float64) * _smoothstep_c2(-0.008 * sc, 0.012 * sc, sx) * (1.0 - _smoothstep_c2(abs(corner[0]) + 0.002 * sc, abs(corner[0]) + 0.012 * sc, sx))
            ul_seal = groups["upper_lip"].astype(np.float64) * _smoothstep_c2(-0.006 * sc, 0.010 * sc, sx) * (1.0 - _smoothstep_c2(abs(corner[0]) - 0.002 * sc, abs(corner[0]) + 0.008 * sc, sx))
            corr_raw[:, 1] += (0.0034 * ll_follow - 0.0014 * ul_seal) * sc
            # Ipsilateral tear-trough-free Duchenne lower-lid squint matching the asymmetric cheek raise!
            corr_raw += _spherical_eyelid_elevation(p, eye_c, m_lid_a * (0.20 + 0.80 * smooth_arch_a), angle_rad=math.radians(2.8), lateral_gather=math.radians(0.7), sgn=sgn)
            pretarsal_a = _gauss(p[:, 1], llid[1] - 0.0046 * sc, 0.0040 * sc) * _smoothstep_c2(llid[1] - 0.0008 * sc, llid[1] - 0.0030 * sc, p[:, 1]) * lid_arch_rim_a
            corr_raw += (0.0005 * sc * m_lid_a * pretarsal_a)[:, None] * normals

            wide_m = geo.exterior_skin & (sx > -0.018 * sc) & (p[:, 1] > corner[1] - 0.018 * sc) & (p[:, 1] < y_canth + 0.008 * sc)
            corr_smooth = geo.regularize_displacement(
                corr_raw, wide_m, 0.16 + 1.8 * np.maximum(philtrum, np.maximum(np.maximum(corner_lift, dimple_tuck), np.maximum(m_lid_a, np.maximum(ll_follow, ul_seal)))),
                bend_weight=3.2, membrane_weight=0.08, cut_lips=False, cut_lids=True, cut_nostril=True,
                hard_zero_mask=upper_med_s,
            )
            corr_smooth[upper_med_s] = 0.0
            opp_gate = _smoothstep_c2(-0.018 * sc, -0.002 * sc, sx)
            residual = corr_smooth * opp_gate[:, None]
            desired = enforce_eyelid_contact_and_thickness(add_pose + residual, p, t, groups, side)
            desired = enforce_dental_arch_clearance(desired, p, t, groups, side=side)
            desired = transfer_interior_surfaces(desired, geo, side=side)
            residual = (desired - add_pose) * opp_gate[:, None]
        else:
            raise ValueError(f"Unknown PSD family: {spec.family}")

        psd_deltas[spec.name] = residual.astype(np.float32)

    enhanced_f32 = {k: v.astype(np.float32) for k, v in enhanced.items()}
    return {
        "landmarks": lm,
        "geodesic": geo,
        "nasolabial": {"L": nlf_L, "R": nlf_R},
        "muscles": muscles,
        "enhanced_arkit": enhanced_f32,
        "psd_deltas": psd_deltas,
        "psd_specs": POSE_CORRECTIVE_SPECS,
    }


def build_psd_driver_definitions() -> dict[str, dict[str, object]]:
    """Return Blender 4.3.2 Simple-Expression driver definitions for all PSD shape keys."""
    out: dict[str, dict[str, object]] = {}
    for spec in POSE_CORRECTIVE_SPECS:
        if "^" in spec.driver_expr:
            raise ValueError(f"Disallowed '^' in PSD driver {spec.name}: {spec.driver_expr}")
        if len(spec.driver_expr) >= 255:
            raise ValueError(f"PSD driver too long ({len(spec.driver_expr)} >= 255): {spec.name}")
        out[spec.name] = {
            "name": spec.name,
            "family": spec.family,
            "side": spec.side,
            "prop_name": f"psd_{spec.name}",
            "shape_key": spec.name,
            "driver_expr": spec.driver_expr,
            "arkit_inputs": list(spec.arkit_inputs),
            "target_pose": dict(spec.target_pose),
            "description": spec.description,
        }
    return out


def evaluate_psd_weights(
    arkit_values: dict[str, float],
    psd_defs: dict[str, dict[str, object]] | None = None,
) -> dict[str, float]:
    """Pure-Python evaluator matching Blender 4.3.2 Simple-Expression semantics for PSD weights."""
    defs = build_psd_driver_definitions() if psd_defs is None else psd_defs
    ns_funcs = {
        "smoothstep": lambda e0, e1, x: float(
            (t := max(0.0, min(1.0, (float(x) - float(e0)) / max(float(e1) - float(e0), 1e-12))))
            * t * (3.0 - 2.0 * t)
        ),
        "clamp": lambda x, lo=0.0, hi=1.0: float(max(float(lo), min(float(hi), float(x)))),
        "pow": lambda x, p: float(math.pow(max(0.0, float(x)), float(p))),
        "min": min,
        "max": max,
        "sqrt": lambda x: math.sqrt(max(0.0, float(x))),
    }
    res: dict[str, float] = {}
    for name, cfg in defs.items():
        env = {k: float(arkit_values.get(k, 0.0)) for k in cfg["arkit_inputs"]}
        res[name] = float(eval(str(cfg["driver_expr"]), {"__builtins__": {}}, {**ns_funcs, **env}))
    return res
