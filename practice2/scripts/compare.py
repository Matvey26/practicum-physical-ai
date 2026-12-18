from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont


NAMES = ["baseline", "max_iters_500", "box_target_strong"]
FONT = ImageFont.truetype(findfont("DejaVu Sans"), 21)
BOLD = ImageFont.truetype(findfont("DejaVu Sans:bold"), 24)


def main():
    root = Path(__file__).resolve().parents[1] / "02_gpu" / "results"
    if Path("comparison.mp4").exists():
        raise FileExistsError("comparison.mp4")
    data = [np.genfromtxt(root / "episodes" / f"{name}.csv", names=True, delimiter=",") for name in NAMES]
    videos = [imageio.get_reader(root / "video" / f"{name}.mp4") for name in NAMES]
    for rows, video in zip(data, videos):
        np.testing.assert_array_equal(rows["seed"], np.arange(42, 52))
        assert (rows["steps"] == 150).all()
        assert video.get_meta_data()["fps"] == 25
        assert video.count_frames() == 760

    # В каждом ролике 10 эпизодов. В кадр попадают reset и каждый второй шаг.
    with imageio.get_writer("comparison.mp4", fps=25, quality=8) as writer:
        for i in range(10):
            frame = Image.new("RGB", (1920, 608), "#122334")
            draw = ImageDraw.Draw(frame)
            for j, (name, rows) in enumerate(zip(NAMES, data)):
                x = j * 640
                row = rows[i]
                color = "#72eaca" if row["success"] else "#ffad85"
                distance = f'{100 * row["distance"]:.2f} см'.replace(".", ",")
                draw.text((x + 24, 16), name, font=BOLD)
                draw.text((x + 616, 18), f"seed {42 + i}", font=FONT, anchor="ra")
                draw.text((x + 24, 561), "До цели в конце эпизода", font=FONT)
                draw.text((x + 616, 559), distance, font=BOLD, fill=color, anchor="ra")
            for _ in range(76):
                for j, video in enumerate(videos):
                    frame.paste(Image.fromarray(video.get_next_data()), (640 * j, 64))
                writer.append_data(np.asarray(frame))
    for video in videos:
        video.close()


if __name__ == "__main__":
    main()
