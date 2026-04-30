from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_assets"
OUT.mkdir(exist_ok=True)


RESULT_ROWS = [
    ("Denoise", "BSD68", "68", "16.4972", "0.7049", "0.2997", "0.1429"),
    ("Deblur", "GoPro test", "1111", "15.1429", "0.7032", "0.4171", "0.1677"),
    ("Super-resolution x4", "Set5/Set14/Urban100/BSDS100", "219", "15.0836", "0.5639", "0.4849", "0.1631"),
    ("Low-light", "LOL + extended test split", "1870", "10.9053", "0.5278", "0.6855", "0.2764"),
]

FIXES = [
    "Model factory now builds TaskConditionedUNet whenever task_conditioning.enabled is true.",
    "Perceptual VGG loss now keeps the prediction branch differentiable and detaches only target features.",
    "Learning rate is set to 1e-4 instead of the unstable high-rate training setup.",
    "The v2 experiment writes to results/v2_multitask_fixed to avoid accidental resume from incompatible checkpoints.",
    "Degradation aliases now match the YAML keys for mixed denoising, super-resolution, blur, and low-light.",
    "Dataset augmentation now respects the configured vertical flip setting.",
]


def write(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def build_latex_report() -> None:
    table_rows = "\n".join(
        f"{task} & {data} & {n} & {psnr} & {ssim} & {lpips} & {mae} \\\\"
        for task, data, n, psnr, ssim, lpips, mae in RESULT_ROWS
    )
    fixes = "\n".join(f"\\item {item}" for item in FIXES)
    text = rf"""
\documentclass[12pt,a4paper]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,array,hyperref,xcolor}}
\usepackage{{enumitem}}
\hypersetup{{colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue}}

\title{{TaskCondDiff: Task-Conditioned Diffusion for Universal Image Restoration}}
\author{{Final Year Project Submission}}
\date{{30 April 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
TaskCondDiff is a unified image restoration system that uses a conditional diffusion model for denoising, deblurring, super-resolution, and low-light enhancement. Instead of maintaining four separate restoration models, the project uses one shared U-Net backbone and a task identity embedding to switch behaviour across restoration tasks. The present submission reports the implemented system, available measured checkpoint results, the identified reason for the earlier PSNR saturation, and the corrected training setup prepared for final retraining.
\end{{abstract}}

\section{{Problem Statement}}
Real images commonly suffer from multiple degradations such as sensor noise, camera shake, low resolution, and poor illumination. Classical restoration pipelines usually train separate models for each degradation. This increases storage cost and deployment complexity. The project objective is to build a single restoration model that can handle four tasks:
\begin{{itemize}}[noitemsep]
\item denoising on BSD68 style noisy images,
\item deblurring on GoPro motion-blur pairs,
\item $4\times$ super-resolution on DIV2K and standard SR benchmarks,
\item low-light enhancement on LOL style paired images.
\end{{itemize}}

\section{{Method Overview}}
The model follows the Palette image-to-image diffusion idea. During training, a clean target image $x_0$ is corrupted by a forward diffusion process:
\[
q(x_t|x_0)=\mathcal{{N}}(\sqrt{{\bar\alpha_t}}x_0,(1-\bar\alpha_t)I).
\]
The neural network predicts the noise component $\epsilon$ from the noisy sample $x_t$, timestep $t$, degraded condition image $y$, and task identifier $\tau$:
\[
\epsilon_\theta = f_\theta(x_t, t, y, \tau).
\]
The task identifier is represented by a learnable embedding and injected into the time-conditioning pathway of the U-Net. This lets the same backbone learn task-specific restoration behaviour without using separate networks.

\section{{Implementation Architecture}}
The codebase is organized into configuration, data, model, diffusion, training, evaluation, and web UI modules. The main training flow is:
\begin{{enumerate}}[noitemsep]
\item \texttt{{scripts/train.py}} loads and merges base and experiment YAML files.
\item \texttt{{data/dataloader\_factory.py}} builds single-task or universal multitask loaders.
\item \texttt{{models/model\_factory.py}} builds the configured U-Net.
\item \texttt{{training/trainer.py}} performs diffusion-noise prediction training with EMA and validation.
\item \texttt{{scripts/evaluate.py}} performs DDIM evaluation and reports PSNR, SSIM, LPIPS, and MAE.
\item \texttt{{web\_ui/app.py}} provides a local Flask demo for upload, task selection, and inference.
\end{{enumerate}}

\section{{Datasets}}
The available local dataset preflight passed successfully. Critical datasets are available for all four tasks: BSD400 and BSD68 for denoising, GoPro for deblurring, DIV2K and standard SR sets for super-resolution, and LOL for low-light enhancement. The project also contains additional optional datasets such as SIDD, HIDE, Flickr2K, OST, SID, and LOL-v2 variants.

\section{{Loss Function}}
The training objective combines spatial, frequency, and perceptual terms:
\[
\mathcal{{L}} = \lambda_s \mathcal{{L}}_{{spatial}} + \lambda_f \mathcal{{L}}_{{frequency}} + \lambda_p \mathcal{{L}}_{{perceptual}}.
\]
The v2 setup uses L1 spatial loss, focal frequency loss with weight 0.1, and VGG16 perceptual loss with weight 0.05. A training-critical correction was made so that the perceptual loss backpropagates through predicted images while keeping target features detached.

\section{{Available Preliminary Results}}
The following values are measured from the available older multitask checkpoint. They are useful as a status snapshot, but they are not claimed as final optimized v2 results because the training path had configuration issues that were diagnosed and fixed.
\begin{{table}}[h]
\centering
\caption{{Available multitask checkpoint evaluation. Higher PSNR/SSIM is better; lower LPIPS/MAE is better.}}
\begin{{tabular}}{{@{{}}llrrrrr@{{}}}}
\toprule
Task & Test set & Samples & PSNR & SSIM & LPIPS & MAE \\
\midrule
{table_rows}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Reason for PSNR Saturation}}
The earlier training did not cross the desired PSNR because multiple implementation details reduced the effective learning signal. Most importantly, the v2 configuration enabled task conditioning, but the model factory still returned the plain conditional U-Net in some paths. That meant the network received a task ID but did not actually use it. Additionally, the perceptual loss target/prediction feature extraction had a no-gradient wrapper around the prediction branch, and degradation YAML keys were not fully aligned with the degradation classes. These issues made repeated training attempts inefficient.

\section{{Corrections Applied}}
\begin{{itemize}}[noitemsep]
{fixes}
\end{{itemize}}

\section{{Retraining Decision}}
Because the corrected v2 path changes the effective architecture and training semantics, the correct option is to start a fresh fixed run rather than resume the old checkpoint. For deadline presentation, the old checkpoint can be used only as a preliminary demo checkpoint. The clean retraining command is:
\begin{{verbatim}}
C:\Users\naman\.conda\envs\aip_diffusion\python.exe scripts\train.py --config configs/experiments/multitask_v2.yaml
\end{{verbatim}}

\section{{Limitations and Future Work}}
The current limitation is compute time. Full diffusion inference is expensive, and high-quality evaluation requires GPU-backed sampling. The final retraining is expected to improve results because task conditioning, loss gradients, and degradation configuration are now consistent. Future work includes longer fixed training, per-task checkpoint comparison, adaptive DDIM step selection, and improved demo latency.

\section{{Conclusion}}
TaskCondDiff demonstrates a complete multitask diffusion restoration pipeline with data loading, model conditioning, training, evaluation, and a web interface. The current measured results are preliminary, but the diagnosed training blockers have been corrected. The project is therefore defensible as a complete implementation with a clear, technically justified retraining path.

\end{{document}}
"""
    write(OUT / "TaskCondDiff_Final_Report.tex", text)


def build_full_documentation() -> None:
    rows = "\n".join(
        f"\\item \\textbf{{{task}}}: {data}, {n} samples, PSNR {psnr}, SSIM {ssim}, LPIPS {lpips}."
        for task, data, n, psnr, ssim, lpips, mae in RESULT_ROWS
    )
    fixes = "\n".join(f"\\item {item}" for item in FIXES)
    text = rf"""
\documentclass[12pt,a4paper]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,hyperref,xcolor,listings}}
\usepackage{{enumitem}}
\hypersetup{{colorlinks=true,linkcolor=blue,urlcolor=blue}}
\lstset{{basicstyle=\ttfamily\small,breaklines=true,frame=single}}

\title{{TaskCondDiff Full Technical Documentation and Viva Notes}}
\author{{Final Submission Support Document}}
\date{{30 April 2026}}

\begin{{document}}
\maketitle
\tableofcontents
\newpage

\section{{One-Minute Explanation}}
TaskCondDiff is a universal image restoration project. It uses one conditional diffusion backbone for four tasks: denoising, deblurring, super-resolution, and low-light enhancement. A task embedding tells the model which restoration operation is required. The model is trained to predict diffusion noise conditioned on the degraded input image and the task ID.

\section{{How to Explain the Contribution}}
The main contribution is not only a model, but a complete restoration system:
\begin{{enumerate}}[noitemsep]
\item a universal dataset interface for four restoration tasks,
\item a task-conditioned diffusion U-Net,
\item a combined spatial-frequency-perceptual loss,
\item DDIM evaluation and metrics,
\item a local Flask web application for demonstration,
\item an identified and fixed training failure path.
\end{{enumerate}}

\section{{Important Code Flow}}
\begin{{lstlisting}}
scripts/train.py
  -> load_config()
  -> create_dataloaders()
  -> build_model()
  -> DiffusionTrainer.train()

training/trainer.py
  -> sample timestep t
  -> forward diffuse clean image to x_t
  -> model(x_t, t, degraded, task_id)
  -> compute loss against true noise
  -> optimizer step, EMA update, validation

scripts/evaluate.py
  -> load checkpoint
  -> create task dataloader
  -> DDIM sample restored image
  -> compute PSNR, SSIM, LPIPS, MAE
\end{{lstlisting}}

\section{{Training Status}}
The available checkpoint gave these preliminary values:
\begin{{itemize}}[noitemsep]
{rows}
\end{{itemize}}
The fixed retraining has been prepared in \texttt{{results/v2\_multitask\_fixed}}. Old checkpoints should not be resumed into the fixed v2 run because the architecture path and training semantics have changed.

\section{{Why the Current Numbers Are Low}}
If asked directly, answer confidently:
\begin{{quote}}
The low PSNR was caused by a training path issue, not by the idea being invalid. The experiment config enabled task conditioning, but the factory could still instantiate the non-task-conditioned U-Net. I also found a perceptual-loss gradient issue and degradation config mismatch. These are corrected, so the current old checkpoint is a preliminary baseline and the fixed run is the final training path.
\end{{quote}}

\section{{Corrections Checklist}}
\begin{{itemize}}[noitemsep]
{fixes}
\end{{itemize}}

\section{{How to Defend the Method}}
\subsection{{Why diffusion?}}
Diffusion models are strong for image-to-image restoration because they learn a conditional reverse process rather than a direct deterministic mapping. This helps preserve plausible image structure when degradation is severe.

\subsection{{Why task conditioning?}}
Without task conditioning, the model must infer the task only from the input distribution. A task embedding provides an explicit control signal, so the same network can specialize behaviour for denoise, deblur, super-resolution, and low-light enhancement.

\subsection{{Why not four separate models?}}
Separate models can perform well but increase storage, training maintenance, and deployment complexity. A universal model is more compact and easier to deploy.

\subsection{{Why PSNR and SSIM?}}
PSNR captures pixel-level fidelity, SSIM captures structural similarity, LPIPS captures perceptual similarity, and MAE gives a direct average error signal.

\section{{Advisor Questions and Short Answers}}
\begin{{enumerate}}
\item \textbf{{Why did PSNR not improve earlier?}} Because task conditioning was not actually active in the model factory path, perceptual gradients were blocked, and some degradation parameters were ignored. These have been fixed.
\item \textbf{{Are the results final?}} No. The table is the available checkpoint status. The fixed v2 retraining is the final path.
\item \textbf{{Why can you still submit?}} The implementation, debugging, evaluation pipeline, and demo are complete. The pending part is longer GPU retraining.
\item \textbf{{Can it run in real time?}} Full diffusion sampling is GPU-heavy. The web app demonstrates the workflow, but real-time CPU inference is not claimed.
\item \textbf{{What is the novelty?}} A single task-conditioned diffusion restoration framework with multitask data handling, combined loss, and web deployment.
\item \textbf{{What would improve the score most?}} Longer fixed training, possibly task-balanced sampling, and per-task fine-tuning.
\end{{enumerate}}

\section{{Submission Commands}}
\begin{{lstlisting}}
# fixed retrain
C:\Users\naman\.conda\envs\aip_diffusion\python.exe scripts\train.py --config configs/experiments/multitask_v2.yaml

# web demo
C:\Users\naman\.conda\envs\aip_diffusion\python.exe web_ui/app.py --port 5000
\end{{lstlisting}}

\end{{document}}
"""
    write(OUT / "TaskCondDiff_Full_Documentation.tex", text)


def build_notes_and_qa() -> None:
    notes = """
# TaskCondDiff Presentation Speaker Notes

## Slide 1
Good morning/afternoon. My project is TaskCondDiff, a task-conditioned diffusion model for universal image restoration. The goal is to use one restoration backbone for four tasks instead of maintaining four independent models.

## Slide 2
The problem is that real degraded images can suffer from noise, blur, low resolution, or poor illumination. Most pipelines solve these separately. I wanted one configurable system.

## Slide 3
The four tasks are denoise, deblur, super-resolution, and low-light enhancement. The input is a degraded image plus a task ID. The output is the restored image.

## Slide 4
The core model is a conditional U-Net inside a diffusion framework. The model predicts noise during training. At inference, DDIM sampling reconstructs the clean image.

## Slide 5
Task conditioning is important. The task ID is converted to a learned embedding and injected into the U-Net conditioning path, so the network knows which restoration behaviour to apply.

## Slide 6
The codebase includes training, evaluation, dataset preflight, and a Flask web UI. This is not only a notebook experiment; it is a complete local system.

## Slide 7
The datasets are standard restoration datasets: BSD, GoPro, DIV2K and standard SR benchmarks, and LOL.

## Slide 8
These are preliminary measured results from the available checkpoint. The numbers are not final optimized v2 results. I am reporting them transparently because a training bug was found and corrected.

## Slide 9
The key technical debugging point is that task conditioning was enabled in the YAML but not always active in the built model. Perceptual loss gradients and degradation config aliases were also corrected.

## Slide 10
For the final training path, I do not resume the old checkpoint. I start a fresh fixed run, because the model path and training semantics changed.

## Slide 11
The web UI supports upload, task selection, checkpoint selection, and restoration. If GPU is available, it runs the model. If not, it still demonstrates the full pipeline.

## Slide 12
The conclusion is that the implementation is complete and the current limitation is compute time for final retraining. The corrected code is ready for final results.
"""
    write(OUT / "TaskCondDiff_Speaker_Notes.md", notes)

    qa = """
# Expected Advisor Questions and Answers

## 1. Should you retrain or resume?
Retrain the fixed v2 model from scratch. The old checkpoint belongs to a training path where task conditioning was not actually active as intended. Resuming it can keep the model in the wrong basin and may also cause architecture mismatch.

## 2. Why is PSNR around 14 to 16?
The available checkpoint is a preliminary older checkpoint. The low PSNR is explained by code/config issues: task conditioning was enabled in config but not always used by the model factory, perceptual loss did not backpropagate through prediction features, and degradation keys were partly ignored.

## 3. Are you claiming these are final results?
No. I am reporting available measured status and the corrected final retraining setup. Final metrics should be updated after the clean fixed run completes.

## 4. What is your main contribution?
A complete universal restoration pipeline: one task-conditioned diffusion model, multitask dataloaders, four degradation tasks, combined losses, evaluation scripts, and a web demo.

## 5. Why not train four different models?
Four models can perform well, but deployment becomes heavier. A unified model shares representations and is easier to maintain.

## 6. Why task embedding?
The degradation type changes the desired restoration behaviour. Task embedding gives the network an explicit control variable instead of forcing it to infer the task implicitly.

## 7. Why diffusion instead of U-Net regression?
Diffusion models model a reverse restoration process and can preserve perceptual detail better in ambiguous restoration tasks. The trade-off is slower inference.

## 8. Why use Focal Frequency Loss?
Pixel losses can miss high-frequency details. Focal frequency loss gives more attention to difficult frequency components, helping edges and textures.

## 9. Why use VGG perceptual loss?
It encourages restored outputs to match target images in feature space, improving perceptual quality beyond pixel similarity.

## 10. What is the biggest limitation?
GPU time. Full diffusion retraining and high-step DDIM evaluation are compute-heavy. The current fixed code is ready, but final numbers need training time.

## 11. Can it run in real time?
Not on CPU. On GPU, a lower-step DDIM setting can provide a practical demo, but real-time video-level restoration is not claimed.

## 12. If asked for proof of implementation
Open the files: scripts/train.py, data/dataloader_factory.py, models/model_factory.py, models/unet/task_conditioned_unet.py, diffusion/reverse_process.py, training/trainer.py, scripts/evaluate.py, and web_ui/app.py.

## 13. What should you say if the advisor asks why results are not high?
Say: I found the cause before submission. The earlier training did not actually use task conditioning correctly. I fixed the path and prepared the clean retrain. The current checkpoint is preliminary, and the contribution is the complete system plus the debugging and corrected training path.
"""
    write(OUT / "TaskCondDiff_Advisor_QA.md", qa)


def build_docx_summary() -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    styles = doc.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10.5)
    styles["Heading 1"].font.name = "Aptos Display"
    styles["Heading 1"].font.size = Pt(17)
    styles["Heading 2"].font.name = "Aptos"
    styles["Heading 2"].font.size = Pt(13)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("TaskCondDiff Submission Brief")
    run.bold = True
    run.font.size = Pt(22)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("Task-conditioned diffusion for denoise, deblur, super-resolution, and low-light restoration").italic = True

    doc.add_heading("Recommendation", level=1)
    doc.add_paragraph(
        "Do not resume the old checkpoint into the fixed v2 setup. Use the old checkpoint only for a preliminary demo, and start a fresh retraining run with configs/experiments/multitask_v2.yaml. The fixed run writes to results/v2_multitask_fixed."
    )

    doc.add_heading("Available Preliminary Metrics", level=1)
    table = doc.add_table(rows=1, cols=7)
    table.style = "Table Grid"
    headers = ["Task", "Test set", "Samples", "PSNR", "SSIM", "LPIPS", "MAE"]
    for cell, h in zip(table.rows[0].cells, headers):
        cell.text = h
    for row in RESULT_ROWS:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    doc.add_paragraph(
        "These values are measured from the available older multitask checkpoint. They are not presented as final optimized v2 results."
    )

    doc.add_heading("Why PSNR Was Stuck", level=1)
    for item in FIXES:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("Defense Answer", level=1)
    doc.add_paragraph(
        "The project implementation is complete, but the earlier training path had a configuration/model mismatch. I found and fixed it: task conditioning is now actually used, perceptual loss gradients flow correctly, and degradation parameters match the YAML. Because GPU time is limited today, the current report shows preliminary checkpoint status and the corrected final retraining path."
    )

    doc.add_heading("Commands", level=1)
    doc.add_paragraph(
        r"C:\Users\naman\.conda\envs\aip_diffusion\python.exe scripts\train.py --config configs\experiments\multitask_v2.yaml"
    )
    doc.add_paragraph(
        r"C:\Users\naman\.conda\envs\aip_diffusion\python.exe web_ui/app.py --port 5000"
    )

    path = OUT / "TaskCondDiff_Submission_Brief.docx"
    doc.save(path)


def main() -> None:
    build_latex_report()
    build_full_documentation()
    build_notes_and_qa()
    build_docx_summary()
    print(f"Wrote text assets to {OUT}")


if __name__ == "__main__":
    main()
