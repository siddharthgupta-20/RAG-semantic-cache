#!/usr/bin/env python3
"""
Download 100 must-read AI papers for beginners into ./ai_papers/<category>/.
Pure standard library: just run `python download_ai_papers.py`.
Re-running skips files already downloaded. Writes ai_papers/INDEX.md.
"""
import os, re, sys, time, urllib.request

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "ai_papers"
ARXIV_DELAY = 3  # seconds between arXiv requests (their polite-use rule)
UA = "Mozilla/5.0 (paper-downloader; personal study use)"

# (category, year, title, arXiv id OR direct PDF url)
PAPERS = [
    # ---------- 1. Foundations ----------
    ("01_Foundations", 2012, "A Few Useful Things to Know About Machine Learning", "https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf"),
    ("01_Foundations", 1998, "Gradient-Based Learning Applied to Document Recognition (LeNet)", "http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf"),
    ("01_Foundations", 1997, "Long Short-Term Memory", "https://www.bioinf.jku.at/publications/older/2604.pdf"),
    ("01_Foundations", 2010, "Understanding the Difficulty of Training Deep Feedforward Networks (Xavier init)", "https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf"),
    ("01_Foundations", 2012, "ImageNet Classification with Deep CNNs (AlexNet)", "https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf"),
    ("01_Foundations", 2014, "Dropout - A Simple Way to Prevent Overfitting", "https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf"),
    ("01_Foundations", 2014, "Adam - A Method for Stochastic Optimization", "1412.6980"),
    ("01_Foundations", 2015, "Batch Normalization", "1502.03167"),
    ("01_Foundations", 2015, "Delving Deep into Rectifiers (He init, PReLU)", "1502.01852"),
    ("01_Foundations", 2016, "Layer Normalization", "1607.06450"),
    ("01_Foundations", 2016, "An Overview of Gradient Descent Optimization Algorithms", "1609.04747"),
    ("01_Foundations", 2015, "Distilling the Knowledge in a Neural Network", "1503.02531"),
    ("01_Foundations", 2018, "The Lottery Ticket Hypothesis", "1803.03635"),
    ("01_Foundations", 2016, "Understanding Deep Learning Requires Rethinking Generalization", "1611.03530"),
    ("01_Foundations", 2014, "Explaining and Harnessing Adversarial Examples", "1412.6572"),

    # ---------- 2. Computer Vision ----------
    ("02_Computer_Vision", 2014, "Very Deep Convolutional Networks (VGG)", "1409.1556"),
    ("02_Computer_Vision", 2014, "Going Deeper with Convolutions (GoogLeNet)", "1409.4842"),
    ("02_Computer_Vision", 2015, "Deep Residual Learning for Image Recognition (ResNet)", "1512.03385"),
    ("02_Computer_Vision", 2016, "Densely Connected Convolutional Networks (DenseNet)", "1608.06993"),
    ("02_Computer_Vision", 2017, "MobileNets", "1704.04861"),
    ("02_Computer_Vision", 2019, "EfficientNet", "1905.11946"),
    ("02_Computer_Vision", 2015, "U-Net", "1505.04597"),
    ("02_Computer_Vision", 2013, "Visualizing and Understanding Convolutional Networks", "1311.2901"),
    ("02_Computer_Vision", 2015, "Faster R-CNN", "1506.01497"),
    ("02_Computer_Vision", 2015, "You Only Look Once (YOLO)", "1506.02640"),
    ("02_Computer_Vision", 2016, "Feature Pyramid Networks", "1612.03144"),
    ("02_Computer_Vision", 2017, "Mask R-CNN", "1703.06870"),
    ("02_Computer_Vision", 2020, "An Image is Worth 16x16 Words (ViT)", "2010.11929"),
    ("02_Computer_Vision", 2021, "Swin Transformer", "2103.14030"),
    ("02_Computer_Vision", 2020, "End-to-End Object Detection with Transformers (DETR)", "2005.12872"),
    ("02_Computer_Vision", 2020, "A Simple Framework for Contrastive Learning (SimCLR)", "2002.05709"),
    ("02_Computer_Vision", 2019, "Momentum Contrast (MoCo)", "1911.05722"),
    ("02_Computer_Vision", 2021, "Masked Autoencoders Are Scalable Vision Learners (MAE)", "2111.06377"),
    ("02_Computer_Vision", 2023, "Segment Anything (SAM)", "2304.02643"),
    ("02_Computer_Vision", 2016, "Grad-CAM", "1610.02391"),

    # ---------- 3. Generative Models ----------
    ("03_Generative_Models", 2013, "Auto-Encoding Variational Bayes (VAE)", "1312.6114"),
    ("03_Generative_Models", 2014, "Generative Adversarial Networks", "1406.2661"),
    ("03_Generative_Models", 2015, "DCGAN", "1511.06434"),
    ("03_Generative_Models", 2017, "Wasserstein GAN", "1701.07875"),
    ("03_Generative_Models", 2016, "Image-to-Image Translation (pix2pix)", "1611.07004"),
    ("03_Generative_Models", 2017, "CycleGAN", "1703.10593"),
    ("03_Generative_Models", 2015, "A Neural Algorithm of Artistic Style", "1508.06576"),
    ("03_Generative_Models", 2018, "StyleGAN", "1812.04948"),
    ("03_Generative_Models", 2020, "Denoising Diffusion Probabilistic Models (DDPM)", "2006.11239"),
    ("03_Generative_Models", 2020, "Score-Based Generative Modeling through SDEs", "2011.13456"),
    ("03_Generative_Models", 2021, "Latent Diffusion Models (Stable Diffusion)", "2112.10752"),
    ("03_Generative_Models", 2021, "CLIP - Learning Transferable Visual Models", "2103.00020"),
    ("03_Generative_Models", 2022, "Hierarchical Text-Conditional Image Generation (DALL-E 2)", "2204.06125"),
    ("03_Generative_Models", 2020, "NeRF", "2003.08934"),

    # ---------- 4. NLP & Transformers ----------
    ("04_NLP_Transformers", 2013, "Efficient Estimation of Word Representations (word2vec)", "1301.3781"),
    ("04_NLP_Transformers", 2013, "Distributed Representations of Words and Phrases", "1310.4546"),
    ("04_NLP_Transformers", 2014, "GloVe", "https://nlp.stanford.edu/pubs/glove.pdf"),
    ("04_NLP_Transformers", 2014, "Sequence to Sequence Learning", "1409.3215"),
    ("04_NLP_Transformers", 2014, "Neural Machine Translation by Jointly Learning to Align and Translate", "1409.0473"),
    ("04_NLP_Transformers", 2015, "Subword Units - Byte Pair Encoding", "1508.07909"),
    ("04_NLP_Transformers", 2017, "Attention Is All You Need", "1706.03762"),
    ("04_NLP_Transformers", 2018, "Deep Contextualized Word Representations (ELMo)", "1802.05365"),
    ("04_NLP_Transformers", 2018, "Improving Language Understanding by Generative Pre-Training (GPT-1)", "https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf"),
    ("04_NLP_Transformers", 2018, "BERT", "1810.04805"),
    ("04_NLP_Transformers", 2019, "Language Models are Unsupervised Multitask Learners (GPT-2)", "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"),
    ("04_NLP_Transformers", 2019, "RoBERTa", "1907.11692"),
    ("04_NLP_Transformers", 2019, "DistilBERT", "1910.01108"),
    ("04_NLP_Transformers", 2019, "Exploring the Limits of Transfer Learning (T5)", "1910.10683"),
    ("04_NLP_Transformers", 2019, "Sentence-BERT", "1908.10084"),

    # ---------- 5. Large Language Models ----------
    ("05_LLMs", 2020, "Language Models are Few-Shot Learners (GPT-3)", "2005.14165"),
    ("05_LLMs", 2020, "Scaling Laws for Neural Language Models", "2001.08361"),
    ("05_LLMs", 2022, "Training Compute-Optimal LLMs (Chinchilla)", "2203.15556"),
    ("05_LLMs", 2017, "Outrageously Large Neural Networks (Mixture of Experts)", "1701.06538"),
    ("05_LLMs", 2021, "RoFormer - Rotary Position Embedding", "2104.09864"),
    ("05_LLMs", 2022, "FlashAttention", "2205.14135"),
    ("05_LLMs", 2017, "Deep RL from Human Preferences", "1706.03741"),
    ("05_LLMs", 2022, "Training LMs to Follow Instructions (InstructGPT)", "2203.02155"),
    ("05_LLMs", 2022, "Constitutional AI", "2212.08073"),
    ("05_LLMs", 2023, "Direct Preference Optimization (DPO)", "2305.18290"),
    ("05_LLMs", 2021, "LoRA - Low-Rank Adaptation", "2106.09685"),
    ("05_LLMs", 2023, "QLoRA", "2305.14314"),
    ("05_LLMs", 2022, "Chain-of-Thought Prompting", "2201.11903"),
    ("05_LLMs", 2022, "Large Language Models are Zero-Shot Reasoners", "2205.11916"),
    ("05_LLMs", 2022, "Self-Consistency Improves Chain of Thought", "2203.11171"),
    ("05_LLMs", 2022, "ReAct - Reasoning and Acting", "2210.03629"),
    ("05_LLMs", 2023, "Toolformer", "2302.04761"),
    ("05_LLMs", 2023, "LLaMA", "2302.13971"),
    ("05_LLMs", 2023, "Llama 2", "2307.09288"),
    ("05_LLMs", 2023, "Mistral 7B", "2310.06825"),
    ("05_LLMs", 2024, "The Llama 3 Herd of Models", "2407.21783"),
    ("05_LLMs", 2023, "GPT-4 Technical Report", "2303.08774"),
    ("05_LLMs", 2023, "Mamba - Linear-Time Sequence Modeling", "2312.00752"),
    ("05_LLMs", 2025, "DeepSeek-R1", "2501.12948"),

    # ---------- 6. RAG ----------
    ("06_RAG", 2020, "Retrieval-Augmented Generation for Knowledge-Intensive NLP", "2005.11401"),
    ("06_RAG", 2020, "Dense Passage Retrieval", "2004.04906"),
    ("06_RAG", 2023, "Lost in the Middle", "2307.03172"),

    # ---------- 7. Reinforcement Learning ----------
    ("07_Reinforcement_Learning", 2013, "Playing Atari with Deep RL (DQN)", "1312.5602"),
    ("07_Reinforcement_Learning", 2017, "Proximal Policy Optimization (PPO)", "1707.06347"),
    ("07_Reinforcement_Learning", 2017, "Mastering Chess and Shogi by Self-Play (AlphaZero)", "1712.01815"),
    ("07_Reinforcement_Learning", 2018, "Soft Actor-Critic", "1801.01290"),

    # ---------- 8. Other essentials ----------
    ("08_Other", 2016, "Graph Convolutional Networks", "1609.02907"),
    ("08_Other", 2016, "XGBoost", "1603.02754"),
    ("08_Other", 2017, "A Unified Approach to Interpreting Model Predictions (SHAP)", "1705.07874"),
    ("08_Other", 2016, "WaveNet", "1609.03499"),
    ("08_Other", 2022, "Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)", "2212.04356"),
]


def safe_name(s):
    return re.sub(r"[^\w\-. ]+", "", s).strip().replace(" ", "_")[:90]


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    print(f"Downloading {len(PAPERS)} papers into ./{OUT_DIR}/\n")
    rows, ok, failed = [], 0, []
    for i, (cat, year, title, src) in enumerate(PAPERS, 1):
        is_arxiv = not src.startswith("http")
        url = f"https://arxiv.org/pdf/{src}" if is_arxiv else src
        folder = os.path.join(OUT_DIR, cat)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{i:03d}_{year}_{safe_name(title)}.pdf")
        link = f"https://arxiv.org/abs/{src}" if is_arxiv else src

        if os.path.exists(path) and os.path.getsize(path) > 10_000:
            print(f"[{i:3}/100] skip (exists)  {title}")
            ok += 1; rows.append((i, cat, year, title, link, "ok")); continue

        status = "FAILED"
        for attempt in range(3):
            try:
                data = fetch(url)
                if not data.startswith(b"%PDF"):
                    raise ValueError("response is not a PDF")
                with open(path, "wb") as f:
                    f.write(data)
                status = "ok"; ok += 1
                print(f"[{i:3}/100] ok  {len(data)//1024:>6} KB  {title}")
                break
            except Exception as e:
                err = e
                time.sleep(5 * (attempt + 1))
        if status != "ok":
            failed.append((title, url, err))
            print(f"[{i:3}/100] FAILED  {title}  ({err})")
        rows.append((i, cat, year, title, link, status))
        if is_arxiv:
            time.sleep(ARXIV_DELAY)

    with open(os.path.join(OUT_DIR, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("# Top 100 AI Papers for Beginners\n\n| # | Category | Year | Paper | Status |\n|---|---|---|---|---|\n")
        for i, cat, year, title, link, st in rows:
            f.write(f"| {i} | {cat[3:].replace('_', ' ')} | {year} | [{title}]({link}) | {st} |\n")

    print(f"\nDone: {ok}/{len(PAPERS)} downloaded -> {os.path.abspath(OUT_DIR)}")
    if failed:
        print("\nFailed (open these links manually):")
        for t, u, e in failed:
            print(f"  - {t}: {u}")


if __name__ == "__main__":
    main()