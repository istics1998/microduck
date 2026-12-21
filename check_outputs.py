"""Check the replay videos and build a local gallery after run_all.sh."""
import html
import json
from pathlib import Path

import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parent
EXPECTED = {'microduck': ['alpha_walking', 'alpha_stand', 'velstand', 'alpha_sitstand', 'alpha_ground_pick', 'ball_kick_left', 'ball_kick_right', 'roulade', 'roller', 'roller_crouch']}


def check_video(project, name):
    folder = ROOT / "outputs"
    video = folder / f"{name}.mp4"
    suffix = ".onnx.json" if project == "microduck" else ".json"
    data = json.loads((folder / (name + suffix)).read_text())
    with imageio.get_reader(video) as reader:
        metadata = reader.get_meta_data()
        frames = reader.count_frames()
        reader.get_data(0)
        reader.get_data(frames - 1)
    duration = frames / metadata["fps"]
    if abs(duration - data["seconds"]) > 0.1:
        raise ValueError(f"Video duration {duration} != replay {data['seconds']}")
    if "clip_frames" in data and data["steps"] != data["clip_frames"]:
        raise ValueError("Truncated joint clip")
    if "reference_frames" in data:
        if data["max_reference_frame"] < data["reference_frames"] - 2:
            raise ValueError("Truncated tracking routine")
    return {
        "duration_s": duration,
        "decoded_frames": frames,
        "reset_count": data["reset_count"],
    }


def main():
    rows, cards = [], []
    for project, names in EXPECTED.items():
        for name in names:
            row = {"project": project, "action": name, "passed": False}
            try:
                row.update(check_video(project, name), passed=True)
                title = html.escape(name)
                cards.append(
                    f'<h2>{title}</h2><video controls preload="none" '
                    f'src="outputs/{name}.mp4"></video>'
                )
            except Exception as exc:
                row["error"] = str(exc)
            rows.append(row)
    report = {
        "expected": 10,
        "passed": sum(row["passed"] for row in rows),
        "meaning": "Video completeness and decode check; not motion success or hardware reliability",
        "results": rows,
    }
    (ROOT / "OUTPUT_CHECK.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "outputs.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>回放结果</title>'
        '<style>body{max-width:900px;margin:30px auto;font-family:sans-serif}'
        'video{width:100%;max-width:720px}</style>' + "".join(cards)
    )
    print(f"{report['passed']}/10 videos complete. See OUTPUT_CHECK.json and outputs.html")
    return 0 if report["passed"] == 10 else 1


if __name__ == "__main__":
    raise SystemExit(main())
