"""docs/figures/examples.png: deployed pipeline on random D-Fire TEST images (2 per category, seed 11),
shown with classifier probabilities and YOLO boxes. Titles are green when the image-level verdict is right."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.inference import FirePipeline, draw
p = FirePipeline(); df = pd.read_csv("data/cache/test.csv"); rng = np.random.default_rng(11)
pick = [i for c in ["none", "smoke", "fire", "fire+smoke"] for i in rng.choice(np.where(df.category == c)[0], 2, replace=False)]
fig, axs = plt.subplots(2, 4, figsize=(16, 8))
for ax, i in zip(axs.T.flat, pick):
    img = cv2.cvtColor(cv2.imread(df.path[i]), cv2.COLOR_BGR2RGB); pr = p.classify(img); d = p.decide(pr)
    pred = {(False, False): "none", (False, True): "smoke", (True, False): "fire", (True, True): "fire+smoke"}[(bool(d["fire"]), bool(d["smoke"]))]
    ax.imshow(draw(img, p.detect(img))); ax.axis("off")
    ax.set_title(f"truth: {df.category[i]} | pred: {pred}\nP(fire)={pr['fire']:.2f} P(smoke)={pr['smoke']:.2f}",
                 color="green" if pred == df.category[i] else "red", fontsize=10)
fig.suptitle("Deployed FireVision pipeline on random D-Fire test images (boxes: YOLO11n)"); fig.tight_layout()
fig.savefig("docs/figures/examples.png", dpi=110); print("ok")
