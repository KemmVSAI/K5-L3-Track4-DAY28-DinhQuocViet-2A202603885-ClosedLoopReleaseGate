"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi.

    Giá trị DƯƠNG nghĩa là hệ thống bị tụt hiệu năng dưới áp lực độ trễ (ví dụ 0.90 -> 0.58 => drop = +0.32).

    Sửa B4: suy giảm phải mang dấu dương => `success_0ms - success_200ms`.
    """
    return float(success_0ms) - float(success_200ms)


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo."""
    manifest_valid = bool(evidence.get("manifest_valid", False))
    replay_within_tol = bool(evidence.get("replay_within_tol", False))
    frame_drop_rate = float(evidence.get("frame_drop_rate", float("inf")))
    min_slice_delta = float(evidence.get("min_slice_delta", float("-inf")))
    closed_loop_wilson_low = float(evidence.get("closed_loop_wilson_low", float("-inf")))
    reactive_grid_crash_rate = float(evidence.get("reactive_grid_crash_rate", float("inf")))
    stress_200ms_success = float(evidence.get("stress_200ms_success", float("-inf")))

    rules = {
        "R1_replay_reproducible": bool(manifest_valid and replay_within_tol),
        "R2_realtime_latency": bool(frame_drop_rate <= float(thresholds["max_frame_drop_rate"])),
        "R3_slice_non_regression": bool(min_slice_delta >= -float(thresholds["max_slice_regression"])),
        "R4_closed_loop_wilson": bool(closed_loop_wilson_low >= float(thresholds["min_wilson_low"])),
        "R5_scenario_grid_safety": bool(reactive_grid_crash_rate <= float(thresholds["max_grid_crash_rate"])),
        "R6_latency_robustness": bool(stress_200ms_success >= float(thresholds["min_stress_200ms_success"])),
    }
    failed_rules = [name for name, ok in rules.items() if not ok]
    passed_all = all(rules.values())

    # Xét chặn khẩn cấp ROLLBACK TRƯỚC, rồi mới đến PROMOTE/HOLD.
    rollback = (
        min_slice_delta < float(thresholds["rollback_slice_delta"])
        or reactive_grid_crash_rate > float(thresholds["rollback_crash_rate"])
    )
    if rollback:
        decision = "ROLLBACK"
    elif passed_all:
        decision = "PROMOTE"
    else:
        decision = "HOLD"

    return {"passed_all": passed_all, "rules": rules, "failed_rules": failed_rules, "decision": decision}


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên."""
    promoted = [name for name, rep in candidate_reports.items() if rep["gate"].get("decision") == "PROMOTE"]
    blocked = [name for name in candidate_reports if name not in promoted]

    if promoted:
        # Chọn ứng viên có closed_loop_wilson_low cao nhất; hoà trong 1e-12 -> ưu tiên tên alphabet.
        def _sort_key(name: str):
            return (-float(candidate_reports[name]["closed_loop_wilson_low"]), name)

        selected = sorted(promoted, key=_sort_key)[0]
        return {
            "selected_candidate": selected,
            "action": "PROMOTE",
            "promoted_candidates": sorted(promoted),
            "blocked_candidates": sorted(blocked),
        }

    # Không ứng viên nào đạt cổng: giữ nguyên bản đang chạy, không hard-code tên ứng viên.
    return {
        "selected_candidate": "keep_v1",
        "action": "HOLD_ALL",
        "promoted_candidates": [],
        "blocked_candidates": sorted(candidate_reports.keys()),
    }


SHIELD_TTC_GRID = (0.8, 1.1, 1.4, 1.8, 2.4)
SHIELD_BRAKE_GRID = (1.6, 2.0, 2.3)


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP` trên tập tuning.

    Ưu tiên 1: giảm tỷ lệ va chạm xuống thấp nhất; ưu tiên 2: trong các cặp bằng nhau,
    tối đa hoá điểm trung bình (progress * 0.8^near_misses * 0.9^hard_brakes, va chạm = 0).
    Quy tắc hoà: giữ cặp xuất hiện TRƯỚC khi duyệt lưới (ttc tăng dần ngoài, brake tăng dần trong).
    """
    best: dict | None = None
    best_cr = float("inf")
    best_ms = float("-inf")

    for shield_ttc_s in SHIELD_TTC_GRID:            # vòng ngoài: ttc tăng dần
        for shield_brake in SHIELD_BRAKE_GRID:      # vòng trong: brake tăng dần
            episodes = [
                run_episode_fn(
                    "PercMLP",
                    sc,
                    follower_mode="reactive",
                    shield_ttc_s=shield_ttc_s,
                    shield_brake=shield_brake,
                )
                for sc in tuning_scenarios
            ]
            n = len(episodes)
            collision_rate = float(np.mean([1.0 if e["collided"] else 0.0 for e in episodes])) if n else 0.0
            if n:
                mean_score = float(np.mean([
                    0.0 if e["collided"]
                    else float(e["progress"]) * (0.8 ** int(e["near_misses"])) * (0.9 ** int(e["hard_brakes"]))
                    for e in episodes
                ]))
            else:
                mean_score = 0.0

            better = (
                best is None
                or collision_rate < best_cr - 1e-12
                or (collision_rate <= best_cr + 1e-12 and mean_score > best_ms + 1e-9)
            )
            if better:
                best = {
                    "shield_ttc_s": float(shield_ttc_s),
                    "shield_brake": float(shield_brake),
                    "tuning_collision_rate": collision_rate,
                    "tuning_mean_score": mean_score,
                }
                best_cr = collision_rate
                best_ms = mean_score

    assert best is not None
    return best


def safe_policy_action(obs: dict) -> float:
    """[THỬ THACH MỞ] Bộ điều khiển vòng kín an toàn, kháng nhiễu, kháng trễ, kháng mặt ướt.

    Thiết kế (stateless, chỉ dùng `obs` của từng bước — an toàn khi rớt khung/đổi kịch bản):
        1. Đường trống (`obs_gap is None`): bám tốc độ hành trình bằng P-controller nhẹ để giữ tiến độ.
        2. Có vật cản: bù trễ truyền lệnh (`est_delay_s`) + tuổi khung cảm biến (`obs_age_s`) bằng cách
           trừ quãng đường còn sẽ lăn trước khi lệnh mới có hiệu lực khỏi giãn cách đo được (kịch bản
           xấu nhất coi vật cản có thể đã dừng). Sau đó tính gia tốc giảm NEED `req = v_close^2 / (2 * margin)`.
        3. Phanh BỀN: gia tốc thực thi bị kẹp ở 1,94 m/s² (ngay dưới ngưỡng hard_brake -1,95) để giữ điểm;
           chỉ vượt ngưỡng này khi yêu cầu giảm tốc quá sâu (`req > 2.2`, vật cản đã quá sát).
        4. Mặt ướt: chia lệnh phanh cho brake_eff giả định tệ nhất (0,55) để đạt được giảm tốc mong muốn,
           đồng thời margin đã bù trễ giúp phanh SỚM hơn từ khi mới phát hiện vật cản.
        5. Giãn cách mục tiêu theo thời gian (~1,1 s) để tránh near-miss (true_gap / v_close < 0,7).
    """
    v = float(obs.get("v_ego", 0.0))
    v_cruise = float(obs.get("v_cruise", 1.65))
    gap = obs.get("obs_gap", None)
    v_lead = obs.get("obs_v_lead", None)
    age = float(obs.get("obs_age_s", 0.0) or 0.0)
    delay = float(obs.get("est_delay_s", 0.10) or 0.10)
    wet = bool(obs.get("road_wet", False))

    # Hiệu lực phanh giả định tệ nhất khi mặt ướt (phanh thực tế = lệnh * brake_eff < 1).
    brake_eff = 0.55 if wet else 1.0

    # 1) Bám tốc độ hành trình (giữ tiến độ lộ trình).
    a = 0.85 * (v_cruise - v)

    if gap is None:
        # Đường trống: tăng/giữ tốc hành trình.
        return float(np.clip(a, -2.4, 1.0))

    vl = float(v_lead) if v_lead is not None else 0.0
    v_close = max(0.0, v - vl)

    # 2) Bù trễ lệnh + khung cảm biến cũ: khoảng hở xấu nhất tại lúc lệnh thực thi.
    t_comp = max(0.0, delay) + max(0.0, age)
    gap_exec = min(float(gap) - v * t_comp, float(gap) - v_close * age)
    safe_gap = 0.35
    margin = gap_exec - safe_gap

    if margin <= 0.0:
        # 3) Khẩn cấp: vật cản quá sát sau khi bù trễ -> dừng tối đa ngay.
        return -2.4

    req_stop = (v_close * v_close) / (2.0 * margin)
    # 5) Giữ giãn cách theo thời gian (~1,1 s) để tránh near-miss.
    req_follow = 0.90 * (v - margin / 1.1)
    req = max(0.0, req_stop, req_follow)

    if req <= 1e-6:
        # Giãn cách thoải mái: hạn chế tăng tốc nhẹ cho tới khi thoáng hẳn.
        return float(np.clip(min(a, 0.6), -2.4, 1.0))

    if req > 2.2:
        # Khẩn cấp sâu: chấp nhận bị tính hard_brake, an toàn trước tiên.
        a_des_exec = min(2.4, req * 1.05)
    else:
        # Phanh bền: kẹp gia tốc THỰC THI ở 1,94 m/s² (dưới ngưỡng -1,95 hard brake).
        a_des_exec = min(1.94, req * 1.02)

    a_cmd = -a_des_exec / brake_eff
    return float(np.clip(min(a, a_cmd), -2.4, 1.0))
