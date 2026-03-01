from pptx import Presentation
from pptx.util import Pt
from pathlib import Path

out_path = Path(r"e:\Projects\Automated_Machine_Learning\activity\presentation.pptx")
out_path.parent.mkdir(parents=True, exist_ok=True)

prs = Presentation()

slides = [
    ("Automated Machine Learning for Computer Vision", "End-to-End Multi-Module System | March 2026"),
    ("Problem and Motivation", "Need robust, reproducible CV workflows with modular training, evaluation, and explainability."),
    ("System Architecture", "Data -> Preprocessing -> Training -> Evaluation -> Explainability -> Artifacts"),
    ("Datasets and Setup", "Digits, CIFAR-10 subset, synthetic pipelines; Python 3.11 + TensorFlow/Keras + OpenCV + Optuna"),
    ("AutoML Results", "Accuracy 0.9067 | Precision 0.9117 | Recall 0.9067 | F1 0.9077"),
    ("Medical Imaging CNN", "Two-phase transfer learning, evaluation plots, model artifact, Grad-CAM output"),
    ("Segmentation and Gesture", "U-Net synthetic segmentation + gesture classifier fallback workflow"),
    ("Object, Face, MATLAB Integration", "Execution validated, outputs generated, interoperability tested"),
    ("Quality and Fixes", "Runtime issues fixed, diagnostics cleared, comments removed, project stabilized"),
    ("Conclusion and Next Steps", "Submission-ready package with models, outputs, report, and reproducible run instructions"),
]

for title, body in slides:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    text_frame = slide.placeholders[1].text_frame
    text_frame.clear()
    p = text_frame.paragraphs[0]
    p.text = body
    p.font.size = Pt(22)

prs.save(out_path)
print(f"Created: {out_path}")
