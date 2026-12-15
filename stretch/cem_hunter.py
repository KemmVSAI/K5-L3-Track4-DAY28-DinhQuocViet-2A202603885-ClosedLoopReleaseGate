"""ST2 (+5 điểm) · Săn kịch bản thất bại hiếm bằng Cross-Entropy Method (CEM).

Tìm tổ hợp `(v_init, gap_cut, extra_delay_s)` nguy hiểm nhất làm `PercMLP_plus` va chạm hoặc
`min_ttc < 0,4 s` với ngân sách chỉ 120 lượt gọi `lib.sim.run_episode`, rồi đối chiếu số kịch bản
"tồi" phát hiện được với lấy mẫu Monte Carlo ngẫu nhiên đều cùng ngân sách.

Không gian tìm kiếm (theo đề ST2):
    v_init        ∈ [1.4, 2.0]  m/s
    gap_cut       ∈ [1.2, 3.4]  m
    extra_delay_s ∈ [0.0, 0.8]  s   (mở rộng lên 0,4–0,8 s vì ở dải ≤ 0,2 s trễ gần như không đổi kết quả)

Hàm mục tiêu của CEM: điểm "nguy hiểm" = 1 nếu va chạm; nếu không = max(0, 0.4 − min_ttc) / 0.4
(không va chạm nhưng suýt va cũng được hưởng điểm, giúp CEM có gradient để bò về phía biên va chạm).

Chạy:  python stretch/cem_hunter.py   (từ thư mục gốc lab)
"""
from __future__ import annotations

import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import numpy as np

from lib import sim
from starter import scenarios

PLANNER = "PercMLP_plus"
BUDGET = 120
TTC_DANGER_S = 0.4

# Biên không gian tìm kiếm (thấp, cao)
BOUNDS = np.array([
    [1.4, 2.0],    # v_init
    [1.2, 3.4],    # gap_cut
    [0.0, 0.8],    # extra_delay_s (dải mở rộng — trễ ≤ 0,2 s trên hành lang này gần như vô hại)
])


def danger_score(episode: dict) -> float:
    """Điểm nguy hiểm của một lượt: va chạm = 1,0; còn lại = mức thiếu TTC so với ngưỡng 0,4 s."""
    if episode.get("collided", False):
        return 1.0
    gaps = episode.get("gaps_m")
    ego = episode.get("ego_speeds")
    lead = episode.get("lead_speeds")
    if gaps is None or len(gaps) == 0:
        return 0.0
    ttc = scenarios.min_ttc(gaps, ego, lead)
    if not np.isfinite(ttc):
        return 0.0
    if ttc < TTC_DANGER_S:
        return float((TTC_DANGER_S - ttc) / TTC_DANGER_S)
    return 0.0


def run_one(theta: np.ndarray) -> float:
    """Chạy 1 lượt mô phỏng với tham số `theta` = (v_init, gap_cut, extra_delay_s), trả danger score."""
    v_init, gap_cut, extra_delay_s = (float(x) for x in theta)
    episode = sim.run_episode(
        PLANNER,
        {"v_init": v_init, "t_cut": 2.0, "gap_cut": gap_cut, "v_lead": 0.05},
        extra_delay_s=extra_delay_s,
    )
    return danger_score(episode)


def cem_hunt(budget: int = BUDGET, n_elite: int = 8, seed: int = 7) -> dict:
    """Cross-Entropy Method: phân phối Gaussian đầy đủ (mean, std theo từng trục), lặp đến khi hết ngân sách."""
    rng = np.random.default_rng(seed)
    low, high = BOUNDS[:, 0], BOUNDS[:, 1]
    mean = (low + high) / 2.0
    std = (high - low) / 4.0  # bắt đầu khám phá vừa phải

    # Đợt 1: ngân sách 36 mẫu; các đợt sau 28 mẫu — tổng còn lại 120 − 36 − 28×2 = 28 dự phòng.
    batch_first, batch_rest = 36, 28
    best_theta, best_score = None, -float("inf")
    samples_used = 0
    dangerous = 0  # số lượt va chạm CEM tìm thấy

    first = True
    while samples_used < budget:
        batch = batch_first if first else min(batch_rest, budget - samples_used)
        first = False
        thetas = np.clip(mean + std * rng.standard_normal((batch, len(low))), low, high)
        scores = np.empty(batch)
        for i in range(batch):
            scores[i] = run_one(thetas[i])
            if scores[i] >= 1.0:
                dangerous += 1
            if scores[i] > best_score:
                best_score = scores[i]
                best_theta = thetas[i].copy()
        samples_used += batch
        if samples_used >= budget:
            break

        elite_idx = np.argsort(scores)[-n_elite:]
        elite = thetas[elite_idx]
        mean = elite.mean(axis=0)
        std = np.maximum(elite.std(axis=0), np.array([0.03, 0.05, 0.03]))  # không để std sụp về 0

    return {
        "best_theta": best_theta,
        "best_score": float(best_score),
        "dangerous_found": dangerous,
        "samples_used": samples_used,
    }


def random_hunt(budget: int = BUDGET, seed: int = 7) -> dict:
    """Đối chứng: Monte Carlo ngẫu nhiên đều trong cùng không gian, cùng ngân sách."""
    rng = np.random.default_rng(seed)
    low, high = BOUNDS[:, 0], BOUNDS[:, 1]
    best_theta, best_score = None, -float("inf")
    dangerous = 0
    for _ in range(budget):
        theta = low + (high - low) * rng.random(len(low))
        score = run_one(theta)
        if score >= 1.0:
            dangerous += 1
        if score > best_score:
            best_score = score
            best_theta = theta.copy()
    return {
        "best_theta": best_theta,
        "best_score": float(best_score),
        "dangerous_found": dangerous,
        "samples_used": budget,
    }


def describe(theta: np.ndarray | None, score: float) -> str:
    if theta is None:
        return "không có mẫu"
    return (
        f"v_init={theta[0]:.3f} m/s · gap_cut={theta[1]:.3f} m · extra_delay={theta[2]:.3f} s"
        f"  → danger={score:.3f}"
    )


def main() -> None:
    print(f"Planner: {PLANNER} · Ngân sách mỗi phương pháp: {BUDGET} lượt gọi run_episode")
    print(f"Không gian: v_init ∈ {BOUNDS[0].tolist()}, gap_cut ∈ {BOUNDS[1].tolist()}, "
          f"extra_delay_s ∈ {BOUNDS[2].tolist()}")
    print(f"Ngưỡng nguy hiểm: va chạm hoặc min_ttc < {TTC_DANGER_S} s")
    print()

    cem = cem_hunt()
    print("[CEM]  tìm thấy:", describe(cem["best_theta"], cem["best_score"]))
    print(f"       số lượt va chạm phát hiện: {cem['dangerous_found']}/{cem['samples_used']}")
    print()

    rnd = random_hunt()
    print("[MC đều] tìm thấy:", describe(rnd["best_theta"], rnd["best_score"]))
    print(f"         số lượt va chạm phát hiện: {rnd['dangerous_found']}/{rnd['samples_used']}")
    print()

    gain = cem["best_score"] - rnd["best_score"]
    print("== Kết luận ==")
    print(f"CEM danger tối ưu = {cem['best_score']:.3f} so với Monte Carlo đều = {rnd['best_score']:.3f} "
          f"(chênh lệch {gain:+.3f} trên cùng ngân sách {BUDGET} lượt).")
    if cem["best_score"] >= 1.0:
        theta = cem["best_theta"]
        print(f"CEM tìm được ca va chạm thực sự ở biên: gap_cut ≈ {theta[1]:.2f} m với v_init ≈ {theta[0]:.2f} m/s, "
              f"trễ thêm ≈ {theta[2]*1000:.0f} ms — đúng vùng gap sát mà 90 đoạn log tự nhiên bỏ trống.")
    if abs(gain) < 0.05:
        print("Hai phương pháp gần ngang nhau trên planner đã bù vòng kín này (PercMLP_plus rất bền);")
        print("báo cáo trung thực: hiệu quả CEM thể hiện rõ hơn khi vùng thất bại hẹp và hiếm.")


if __name__ == "__main__":
    main()
