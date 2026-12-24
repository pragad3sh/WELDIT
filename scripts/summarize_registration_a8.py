"""Recompute the per-part A8 pose-ambiguity tradeoff from evaluator CSV."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
import numpy as np
from scripts.eval_registration import symmetry_transforms
from weldit.core.registration import _poses_ambiguous


def summarize(source: Path, destination: Path) -> list[dict]:
    cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    rcfg = cfg["registration"]
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    results = []
    for part in ("t_joint", "l_bracket", "box_hole"):
        for noise in sorted({float(row["noise_std_m"]) for row in rows}):
            group = [row for row in rows if row["part"] == part and float(row["noise_std_m"]) == noise]
            for margin in rcfg["pose_ambiguity_margin_values"]:
                counts = {key: 0 for key in ("CORRECT_FOUND", "WRONG_FOUND", "AMBIGUOUS_POSE", "AMBIGUOUS", "NOT_FOUND")}
                for row in group:
                    designs = sorted(json.loads(row["design_details"]), key=lambda item: (-item["score"], item["design_id"]))
                    if not designs:
                        counts["NOT_FOUND"] += 1
                        continue
                    gap = designs[0]["score"] - (designs[1]["score"] if len(designs) > 1 else 0.0)
                    if gap < float(rcfg["design_score_margin"]):
                        counts["AMBIGUOUS"] += 1
                        continue
                    top = designs[0]
                    if top["design_id"] != part:
                        counts["WRONG_FOUND"] += 1
                        continue
                    poses = [np.asarray(pose, float) for pose in top["poses"]]
                    if _poses_ambiguous(poses, top["pose_scores"], {**rcfg, "pose_score_margin": float(margin)},
                                        symmetry_transforms(part)):
                        counts["AMBIGUOUS_POSE"] += 1
                        continue
                    if not top["errors"]:
                        counts["NOT_FOUND"] += 1
                        continue
                    position, rotation = top["errors"][0]
                    correct = position <= rcfg["evaluation_position_tolerance_m"] and rotation <= rcfg["evaluation_rotation_tolerance_deg"]
                    counts["CORRECT_FOUND" if correct else "WRONG_FOUND"] += 1
                results.append({"view": group[0]["view"], "part": part, "noise_std_m": noise,
                                "pose_margin": margin, **counts, "scans": len(group)})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for result in results:
        print(result)
    print(f"Wrote {destination}")
    return results


def summarize_l_flips(a8_path: Path, destination: Path) -> list[dict]:
    with a8_path.open(newline="", encoding="utf-8") as stream:
        a8_rows = list(csv.DictReader(stream))
    failed=[]
    for row in a8_rows:
        if row["part"]!="l_bracket" or row["status"]!="AMBIGUOUS_POSE":continue
        candidate=next((item for item in json.loads(row["design_details"])
                        if item["design_id"]=="l_bracket"),None)
        if not candidate:continue
        has_correct=any(p<=.015 and r<=12 for p,r in candidate["errors"])
        has_flipped=any(r>=150 or p>=.10 for p,r in candidate["errors"])
        if has_correct and has_flipped:failed.append(row)
    failed.sort(key=lambda row:(float(row["noise_std_m"]),int(row["trial"])))
    output = []
    for row in failed[:20]:
        detail = next((candidate for candidate in json.loads(row["design_details"])
                       if candidate["design_id"] == "l_bracket"), None)
        correct = []; flipped = []
        if detail:
            for index, (position, rotation) in enumerate(detail["errors"]):
                metrics = {"missing": detail["missing_fractions"][index],
                           "empty": detail["empty_fractions"][index],
                           "score": detail["pose_scores"][index],
                           "position_error_m": position, "rotation_error_deg": rotation}
                if position <= .015 and rotation <= 12:
                    correct.append(metrics)
                elif rotation >= 150 or position >= .10:
                    flipped.append(metrics)
        def best(items):
            # Select the pose closest to its error class, not the one with
            # the most favorable consistency score.
            return min(items,key=lambda item:item["position_error_m"]/.015+
                       item["rotation_error_deg"]/12.) if items else None
        c, f = best(correct), best(flipped)
        output.append({"noise_std_m":row["noise_std_m"],"trial":row["trial"],
            "a8_primary_position_error_m":row["position_error_m"],
            "a8_primary_rotation_error_deg":row["rotation_error_deg"],
            "a8_correct_pose_found":bool(c),"a8_correct_missing_fraction":c["missing"] if c else "",
            "a8_correct_empty_fraction":c["empty"] if c else "",
            "a8_flipped_pose_found":bool(f),"a8_flipped_missing_fraction":f["missing"] if f else "",
            "a8_flipped_empty_fraction":f["empty"] if f else ""})
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    for key in ("a8_correct_missing_fraction","a8_correct_empty_fraction","a8_flipped_missing_fraction","a8_flipped_empty_fraction"):
        values=[float(item[key]) for item in output if item[key]!=""]
        print(f"{key}: n={len(values)} median={np.median(values) if values else float('nan'):.4f} mean={np.mean(values) if values else float('nan'):.4f}")
    print(f"L flipped-pose consistency cases={len(output)}; detailed rows={destination}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--l-flips", action="store_true")
    args = parser.parse_args()
    suffix="l_pose_consistency" if args.l_flips else "margin_curve"
    destination = args.output or ROOT / "assets" / f"registration_{suffix}_a8_{args.source.stem}.csv"
    if args.l_flips:
        summarize_l_flips(args.source,destination)
    else:
        summarize(args.source, destination)


if __name__ == "__main__":
    main()
