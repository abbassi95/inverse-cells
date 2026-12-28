"""MP4 versions (1920 x 1080) of the GIF files in figures/, Windows only. python studies/mp4.py passes sweep"""
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image

for name in sys.argv[1:]:
    g = Image.open(f"figures/{name}.gif")
    with tempfile.TemporaryDirectory() as d:
        lines = []
        for i in range(g.n_frames):
            g.seek(i)
            q = g.convert("RGB")
            w = 1920
            q = q.resize((w, round(q.height * w / q.width)), Image.Resampling.LANCZOS)
            c = Image.new("RGB", (1920, 1080), q.getpixel((2, 2)))
            c.paste(q, (0, (1080 - q.height) // 2))
            c.save(f"{d}/{i:04d}.png")
            lines.append(f"{i:04d}.png {g.info['duration']}")
        Path(d, "frames.txt").write_text("\n".join(lines))
        subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(Path(__file__).with_name("mp4.ps1")), d,
                        str(Path(f"figures/{name}.mp4").resolve())], check=True)
