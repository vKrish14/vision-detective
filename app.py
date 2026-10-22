from __future__ import annotations

import hashlib
import random
import time
from io import BytesIO

import streamlit as st
from PIL import Image, ImageOps

from vision_detective.augment import TRANSFORMS, transform_image
from vision_detective.dataset import CLASSES, load_image_pool, make_puzzle
from vision_detective.display import prepare_display
from vision_detective.game import fresh_stats, record_answer, score_round
from vision_detective.model import predict
from vision_detective.live_detector import LiveObjectHunt

IMAGE_ARCHIVE_VERSION = "stl10-96-v2"


st.set_page_config(page_title="Vision Detective", page_icon="🔎", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root{--night:#10181b;--navy:#172327;--panel:#1d2b2f;--line:#34464a;--paper:#f2ead9;--muted:#aeb7b2;--rust:#df795d;--gold:#e7bd6c;--green:#b8d6aa}
.stApp{background:radial-gradient(ellipse at 14% 0%,#26383a 0%,#172226 38%,#101719 78%);color:var(--paper)}
html,body,[class*="css"]{font-family:'Segoe UI',Inter,system-ui,sans-serif}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1440px;padding-top:1.35rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#172326,#121a1d);border-right:1px solid var(--line)}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(35,51,54,.96),rgba(24,36,39,.98));border:1px solid #435558;border-radius:13px;padding:15px 17px;box-shadow:0 8px 24px rgba(0,0,0,.13)}
[data-testid="stMetricLabel"]{color:#b8c1ba;font-family:Consolas,monospace;text-transform:uppercase;letter-spacing:.07em;font-size:11px}
.mast{display:flex;align-items:center;justify-content:space-between;padding:6px 0 17px;border-bottom:1px solid #405053;margin-bottom:22px}
.mast-left{display:flex;align-items:center;gap:13px}.seal{width:46px;height:46px;border:1px solid #ddbd79;border-radius:13px;display:grid;place-items:center;color:#f0cc82;background:linear-gradient(145deg,#354448,#1e2b2e);font:700 14px Georgia,serif;letter-spacing:-1px;box-shadow:0 5px 16px rgba(0,0,0,.2)}
.kicker{font:11px Consolas,monospace;letter-spacing:.18em;color:var(--gold);text-transform:uppercase}.status{font:11px Consolas,monospace;color:#b9d8a6;border:1px solid #47634a;background:rgba(61,91,62,.18);border-radius:999px;padding:8px 12px;letter-spacing:.08em}
.hero-layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(280px,370px);gap:34px;align-items:center;margin:4px 0 20px}
.hero-title{font:700 clamp(38px,5.2vw,64px)/.98 Georgia,'Times New Roman',serif;letter-spacing:-.045em;color:#f4eddf;margin:0}.hero-sub{color:#bdc8c2;font-size:15px;line-height:1.7;max-width:690px;margin:14px 0 0}
.student-card{background:linear-gradient(145deg,rgba(39,56,59,.94),rgba(25,37,40,.96));border:1px solid #526264;border-radius:14px;padding:17px 19px;box-shadow:0 12px 30px rgba(0,0,0,.18)}
.student-head{display:flex;align-items:center;gap:12px;padding-bottom:13px;border-bottom:1px solid #46575a}.student-mark{width:36px;height:36px;border-radius:10px;display:grid;place-items:center;background:rgba(231,189,108,.13);border:1px solid rgba(231,189,108,.38);color:var(--gold);font:700 16px Georgia,serif}.student-label,.student-meta span{display:block;color:#aebbb5;font:10px Consolas,monospace;letter-spacing:.14em;text-transform:uppercase}.student-name{color:#f1eadb;font:600 17px 'Segoe UI',sans-serif;margin-top:3px}.student-meta{display:grid;grid-template-columns:.8fr 1.5fr;gap:14px;padding-top:13px}.student-meta strong{display:block;color:#eee7d8;font-size:12px;font-weight:600;margin-top:5px;line-height:1.4}
.case-card{background:linear-gradient(135deg,rgba(42,58,59,.94),rgba(30,43,45,.94));border:1px solid #4a5a5b;border-left:3px solid var(--rust);padding:15px 18px;border-radius:10px;margin:0 0 22px;box-shadow:0 8px 22px rgba(0,0,0,.13)}
.case-id{font:10px Consolas,monospace;letter-spacing:.15em;color:#f08b6c;text-transform:uppercase}.case-copy{color:#e1ddcf;margin-top:6px;font-size:14px;line-height:1.55}
.mode-label{font:11px Consolas,monospace;letter-spacing:.14em;text-transform:uppercase;color:var(--gold);margin:8px 0}
.evidence-tag{font:11px Consolas,monospace;letter-spacing:.09em;color:#dbcda9;text-align:center;padding:8px 0 12px;border-bottom:1px solid #425054;margin-bottom:14px}
.evidence-tag.altered{color:#ff9c7d;border-color:#a9523d;font-weight:700}
.image-note{color:#b9c2bb;font:12px Consolas,monospace;letter-spacing:.02em;margin:4px 0 14px}
[data-testid="stImage"] img{border-radius:4px}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#455457!important;background:rgba(27,39,42,.48)}
.note{background:#1c292c;border:1px solid #405053;border-radius:5px;padding:14px 16px;color:#d9ddd2}
div.stButton>button{border-radius:9px;border:1px solid #756a57;min-height:44px;font:600 13px 'Segoe UI',sans-serif;letter-spacing:.02em;transition:all .18s ease}
div.stButton>button[kind="primary"]{background:linear-gradient(135deg,#e98969,#d96f55);border-color:#e98969;color:#1c1916;box-shadow:0 5px 15px rgba(217,111,85,.16)}
div.stButton>button:hover{border-color:var(--gold);color:var(--gold)}
.stTabs [data-baseweb="tab-list"]{gap:8px}
section[data-testid="stSidebar"] h2{font:11px Consolas,monospace;letter-spacing:.14em;text-transform:uppercase;color:var(--gold)}
@media(max-width:1100px){.hero-layout{grid-template-columns:minmax(0,1fr);gap:18px}.student-card{max-width:560px}.student-meta{grid-template-columns:.8fr 1.5fr}}
@media(max-width:600px){.status{display:none}.hero-title{font-size:40px}.student-card{padding:15px}.student-meta{grid-template-columns:1fr 1.5fr}}
</style>
<div class="mast"><div class="mast-left"><div class="seal">VD</div><div><div class="kicker">Thapar · Edge AI Lab</div><div style="font:12px Consolas,monospace;color:#aeb7b2;margin-top:4px">IMAGE GAMES</div></div></div><div class="status"> &nbsp;Dataset:STL-10</div></div>
<div class="hero-layout"><div><h1 class="hero-title">Vision Detective</h1><p class="hero-sub">A visual investigation into altered evidence and model robustness. Find the clue, make your call, then compare it with real computer vision.</p></div><div class="student-card"><div class="student-head"><div class="student-mark">T</div><div><div class="student-label">Team</div><div class="student-name">Built by</div></div></div><div class="student-meta"><div><span>Krishnal Vaid</span><strong>102308042</strong></div><div><span>Dhruv Prakash</span><strong>102308033</strong></div><div><span>Kushagra Kundan Pathak</span><strong>102308055</strong></div><div><span>Course</span><strong>Edge AI: Data Center Vision</strong></div></div></div></div>
<div class="case-card"><div class="case-id">Open investigation / 001</div><div class="case-copy">One image was changed. Every clue belongs to the same object class. Can you spot the evidence before the classifier weighs in?</div></div>
""", unsafe_allow_html=True)


def init_state():
    archive_changed = st.session_state.get("image_archive_version") != IMAGE_ARCHIVE_VERSION
    if archive_changed:
        had_active_case = st.session_state.get("puzzle") is not None
        for key, value in {
            "puzzle": None, "round_started": None, "round_difficulty": None,
            "round_done": False, "last_result": None, "spot_predictions": None,
            "spot_prediction_error": None, "ai_result": None, "robust_results": None,
            "ai_sample": None, "ai_sample_category": None,
            "robust_sample": None, "robust_sample_category": None,
        }.items():
            st.session_state[key] = value
        st.session_state["image_archive_version"] = IMAGE_ARCHIVE_VERSION
        st.session_state["archive_update_notice"] = had_active_case
    for category_key in ("ai_category", "robust_category"):
        if st.session_state.get(category_key) not in CLASSES:
            st.session_state[category_key] = CLASSES[0]
    defaults = {
        "stats": fresh_stats(), "puzzle": None, "round_started": None,
        "round_difficulty": None,
        "round_done": False, "last_result": None, "spot_predictions": None,
        "spot_prediction_error": None, "ai_result": None,
        "robust_results": None, "ai_score": 0, "ai_streak": 0,
        "ai_best_streak": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def cached_pool(version: str = IMAGE_ARCHIVE_VERSION):
    del version  # cache key changes when the image archive changes
    return load_image_pool()


def load_pool_or_message():
    try:
        with st.spinner("Opening the local image archive…"):
            return cached_pool(IMAGE_ARCHIVE_VERSION)
    except Exception as exc:
        st.error(f"Image archive could not be opened. Check the connection for its first download. Details: {exc}")
        return None


def digest_image(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


@st.cache_resource(show_spinner=False)
def load_yolo26():
    from ultralytics import YOLO
    return YOLO("yolo26n.pt")


@st.fragment(run_every="1s")
def render_live_metrics(hunt):
    snapshot = hunt.snapshot()
    a, b, c, d = st.columns(4)
    a.metric("Model throughput", f"{snapshot['fps']:.1f} FPS")
    b.metric("This frame", snapshot["objects"], "objects detected")
    c.metric("Mission XP", snapshot["score"])
    d.metric("Latency", f"{snapshot['last_inference_ms']:.0f} ms")
    if snapshot["target_seen"]:
        st.success(f"Target secured: {hunt.target} · +100 XP")
    elif snapshot.get("last_frame_at") is None:
        st.info("Waiting for the first camera frame. Allow camera access in your browser; if no permission prompt appears, open this local app in a browser with camera access enabled.")
    else:
        st.success("Camera connected · live detection is running.")
        st.info(f"Live mission: find a **{hunt.target}** in the camera view.")
    if snapshot.get("error"):
        st.error(f"Frame detection failed: {snapshot['error']}")
    if snapshot["classes"]:
        st.caption("Visible classes this frame: " + " · ".join(f"{name} ×{count}" for name, count in sorted(snapshot["classes"].items())))


def load_source_image(prefix: str):
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"], key=f"{prefix}_upload")
    if upload is not None:
        try:
            with Image.open(BytesIO(upload.getvalue())) as opened:
                return ImageOps.exif_transpose(opened).convert("RGB")
        except Exception as exc:
            st.error(f"Image could not be read: {exc}")
            return None

    category = st.selectbox("Or use an STL-10 sample", CLASSES, key=f"{prefix}_category")
    if st.button("Load sample image", key=f"{prefix}_load_sample"):
        pool = load_pool_or_message()
        if pool:
            st.session_state[f"{prefix}_sample"] = random.choice(pool[category])
            st.session_state[f"{prefix}_sample_category"] = category
            st.rerun()
    sample = st.session_state.get(f"{prefix}_sample")
    sample_category = st.session_state.get(f"{prefix}_sample_category")
    if sample is not None and sample_category == category:
        return sample
    st.caption("Choose a category and load a sample, or upload your own image. The 96 × 96 sample set downloads only when requested.")
    return None


init_state()
archive_update_notice = st.session_state.get("archive_update_notice", False)
st.session_state["archive_update_notice"] = False
if archive_update_notice:
    st.info("The evidence image archive was updated for clarity. The previous case used an older image set, so it has been cleared. Open a new investigation to deal matching evidence.")

with st.sidebar:
    st.markdown("## Case controls")
    difficulty = st.select_slider("Difficulty", ["Easy", "Medium", "Hard"], value="Medium", key="difficulty", disabled=st.session_state.puzzle is not None)
    tile_count = st.radio("Evidence tiles", [6, 9], index=1, horizontal=True, key="tile_count", disabled=st.session_state.puzzle is not None)
    st.markdown("## Investigator record")
    stats = st.session_state.stats
    st.metric("Current score", stats["score"])
    st.metric("Session best", stats["best_score"])
    st.metric("Current streak", stats["streak"])
    st.caption(f"Rounds: {stats['rounds']} · Correct: {stats['correct']}/{stats['answered']} · Longest streak: {stats['longest_streak']}")
    if st.button("Reset case file", width="stretch"):
        st.session_state.stats = fresh_stats()
        st.session_state.puzzle = None
        st.session_state.round_started = None
        st.session_state.round_difficulty = None
        st.session_state.round_done = False
        st.session_state.last_result = None
        st.session_state.spot_predictions = None
        st.session_state.spot_prediction_error = None
        st.session_state.ai_result = None
        st.session_state.robust_results = None
        st.session_state.ai_score = 0
        st.session_state.ai_streak = 0
        st.session_state.ai_best_streak = 0
        st.session_state.hunt_session = None
        st.rerun()
    st.markdown("---")
    st.caption("MobileNetV3 classifies objects. It does not detect tampering. The game knows which tile it altered.")

mode = st.radio(
    "Investigation mode",
    ["Spot the Change", "Outsmart the AI", "Live Object Hunt"],
    horizontal=True,
    label_visibility="collapsed",
    key="active_mode",
)

stats = st.session_state.stats
m1, m2, m3, m4 = st.columns(4)
m1.metric("Case score", stats["score"])
m2.metric("Best score", stats["best_score"])
m3.metric("Solved", f"{stats['correct']}/{stats['answered']}")
m4.metric("Best streak", stats["longest_streak"])

st.markdown(f'<div class="mode-label">Active file / {mode}</div>', unsafe_allow_html=True)


if mode == "Spot the Change":
    with st.container():
        st.subheader("Inspect the evidence wall")
        st.caption("Every tile shows a different 96 × 96 image from one STL-10 category. One has a controlled visual alteration.")
        if st.session_state.puzzle is None:
            st.markdown('<div class="note">Open a new file to deal the evidence. Your round timer starts when the mosaic appears.</div>', unsafe_allow_html=True)
            if st.button("Open investigation", type="primary", width="stretch"):
                pool = load_pool_or_message()
                if pool:
                    st.session_state.puzzle = make_puzzle(pool, difficulty, tile_count, seed=random.randrange(2**32))
                    st.session_state.round_started = time.time()
                    st.session_state.round_difficulty = difficulty
                    st.session_state.round_done = False
                    st.session_state.last_result = None
                    st.session_state.spot_predictions = None
                    st.session_state.spot_prediction_error = None
                    st.rerun()
        else:
            puzzle = st.session_state.puzzle
            image_columns = st.columns(2, gap="large")
            for index, (image, label) in enumerate(zip(puzzle.tiles, puzzle.labels)):
                with image_columns[index % len(image_columns)]:
                    with st.container(border=True):
                        st.image(prepare_display(image, 480), width="stretch")
                        is_revealed_change = st.session_state.round_done and index == puzzle.altered_index
                        tag_class = "evidence-tag altered" if is_revealed_change else "evidence-tag"
                        tag_text = "ALTERED EVIDENCE" if is_revealed_change else "EVIDENCE"
                        st.markdown(f'<div class="{tag_class}">{tag_text} {index + 1:02d} · {label.upper()}</div>', unsafe_allow_html=True)
            st.markdown('<div class="image-note">STL-10 source images are 96 × 96 pixels. The evidence view is enlarged without adding artificial detail.</div>', unsafe_allow_html=True)
            if not st.session_state.round_done:
                with st.form("spot_answer"):
                    evidence_options = [f"Evidence {index + 1:02d}" for index in range(len(puzzle.tiles))]
                    choice = st.selectbox("Which evidence tile was altered?", evidence_options)
                    submitted = st.form_submit_button("Submit finding", type="primary", width="stretch")
                if submitted:
                    choice_index = evidence_options.index(choice)
                    correct = choice_index == puzzle.altered_index
                    elapsed = max(0.0, time.time() - st.session_state.round_started)
                    round_difficulty = st.session_state.round_difficulty or difficulty
                    st.session_state.round_difficulty = round_difficulty
                    points = score_round(correct, elapsed, round_difficulty, st.session_state.stats["streak"])
                    st.session_state.stats = record_answer(st.session_state.stats, correct, points)
                    st.session_state.round_done = True
                    st.session_state.last_result = {"correct": correct, "points": points,
                                                    "elapsed": elapsed, "choice": choice}
                    st.rerun()
            else:
                result = st.session_state.last_result
                if result["correct"]:
                    st.success(f"Finding confirmed · +{result['points']} points · {result['elapsed']:.1f}s")
                else:
                    st.error(f"Finding not confirmed · Evidence {puzzle.altered_index + 1:02d} was changed.")
                round_difficulty = st.session_state.round_difficulty
                st.markdown(f"**Alteration:** {puzzle.transformation} · **Difficulty:** {round_difficulty}")
                before, after = st.columns(2)
                before.image(prepare_display(puzzle.original, 560), caption=f"Evidence {puzzle.altered_index + 1:02d} · Original", width="stretch")
                after.image(prepare_display(puzzle.transformed, 560), caption=f"Evidence {puzzle.altered_index + 1:02d} · Altered", width="stretch")
                explanations = {
                    "Rotation": "Rotation changes orientation and can disrupt learned shape cues.",
                    "Brightness": "Brightness shifts pixel intensity while leaving the object in place.",
                    "Contrast": "Contrast changes the separation between dark and light detail.",
                    "Blur": "Blur removes fine texture; the classifier may still use coarse shape.",
                    "Noise": "Noise adds random pixel variation and competes with image signal.",
                    "Crop": "Cropping removes border context and resizes what remains.",
                }
                st.info(explanations[puzzle.transformation])
                with st.expander("Classifier lab · compare the full prediction profile"):
                    st.caption("MobileNetV3 ranks 1,000 ImageNet classes. Confidence is the model’s softmax score, not a verified probability of correctness.")
                    if st.button("Run classifier comparison", key="spot_compare"):
                        try:
                            with st.spinner("Comparing original and altered evidence on CPU…"):
                                st.session_state.spot_predictions = {
                                    "original": predict(puzzle.original),
                                    "altered": predict(puzzle.transformed),
                                }
                                st.session_state.spot_prediction_error = None
                        except Exception as exc:
                            st.session_state.spot_prediction_error = str(exc)
                    if st.session_state.spot_prediction_error:
                        st.error(f"Model inference failed: {st.session_state.spot_prediction_error}")
                    if st.session_state.spot_predictions:
                        original = st.session_state.spot_predictions["original"]
                        altered = st.session_state.spot_predictions["altered"]
                        same_label = original["top1"]["label"] == altered["top1"]["label"]
                        shared = {item["label"] for item in original["topk"]} & {item["label"] for item in altered["topk"]}
                        confidence_delta = altered["top1"]["confidence"] - original["top1"]["confidence"]
                        a, b, c, d = st.columns(4)
                        a.metric("Top-1 verdict", "Held" if same_label else "Switched")
                        b.metric("Top-1 confidence shift", f"{confidence_delta:+.1%}", help="Altered image confidence minus original image confidence.")
                        c.metric("Top-1 margin · original → altered", f"{original['margin']:.1%} → {altered['margin']:.1%}")
                        d.metric("Top-5 classes retained", f"{len(shared)}/5")
                        left, right = st.columns(2, gap="large")
                        for column, title, prediction in [(left, "Original · ranked classes", original), (right, "Altered · ranked classes", altered)]:
                            with column:
                                st.markdown(f"**{title}**")
                                st.dataframe([{"Rank": i, "ImageNet class": item["label"], "Score": f"{item['confidence']:.1%}"} for i, item in enumerate(prediction["topk"], 1)], hide_index=True, width="stretch")
                        st.markdown("**Signal quality and runtime**")
                        st.dataframe([
                            {"Measure": "Normalized prediction entropy (higher = more diffuse)", "Original": f"{original['normalized_entropy']:.1%}", "Altered": f"{altered['normalized_entropy']:.1%}"},
                            {"Measure": "Top-1 vs runner-up separation", "Original": f"{original['margin']:.1%}", "Altered": f"{altered['margin']:.1%}"},
                            {"Measure": "Model inference time", "Original": f"{original['inference_seconds'] * 1000:.1f} ms", "Altered": f"{altered['inference_seconds'] * 1000:.1f} ms"},
                        ], hide_index=True, width="stretch")
                        st.info(f"Insight: the top class {'survived' if same_label else 'changed'} after **{puzzle.transformation}**. The two top-five lists share {len(shared)} classes; this measures prediction consistency, not image authenticity or accuracy.")
                if st.button("Next investigation", type="primary"):
                    st.session_state.puzzle = None
                    st.session_state.round_started = None
                    st.session_state.round_difficulty = None
                    st.session_state.round_done = False
                    st.session_state.last_result = None
                    st.session_state.spot_predictions = None
                    st.session_state.spot_prediction_error = None
                    st.rerun()
    with st.container():
        st.subheader("Scoring docket")
        st.markdown('<div class="note"><b>Correct finding</b> — 100 points<br><b>Time bonus</b> — up to 50<br><b>Streak bonus</b> — up to 25<br><br>Easy ×1.0 &nbsp; Medium ×1.2 &nbsp; Hard ×1.5<br><br>The difficulty multiplier applies to base points and bonuses. Incorrect findings score zero.</div>', unsafe_allow_html=True)
        st.markdown("#### Case notes")
        st.write("The altered tile is the game's ground truth. The model is only a classifier; a stable prediction does not prove the image is unchanged or correctly classified.")


elif mode == "Outsmart the AI":
    st.subheader("Classifier Showdown · call the model’s bluff")
    st.caption("A guided experiment: inspect an image, choose a visual change, forecast the model’s reaction, then compare your call with its actual predictions.")
    with st.container(border=True):
        st.markdown("#### How to play")
        how1, how2, how3 = st.columns(3)
        how1.markdown("**1 · Choose evidence**\n\nUpload an image or load a labeled STL-10 sample.")
        how2.markdown("**2 · Make your call**\n\nPick a transformation and intensity. Look at both images, then forecast what the model will do.")
        how3.markdown("**3 · Reveal the result**\n\nRun MobileNetV3. Compare the original and transformed rankings to see whether your forecast was right.")
        st.markdown("#### The terms, in plain language")
        term1, term2, term3 = st.columns(3)
        term1.markdown("**Top-1**\n\nThe model’s first-place class: the label with the highest score for that image.")
        term2.markdown("**Top five**\n\nThe five highest-scoring labels, shown in rank order. It is a shortlist of guesses, not five objects found in the image.")
        term3.markdown("**Score**\n\nA softmax score from 0 to 100% showing how the model distributed its scores among ImageNet’s 1,000 classes. It is not a measured chance of being correct.")
        with st.expander("See a worked example · illustrative numbers"):
            st.markdown("**Original:** Labrador 44%, Golden retriever 18% … → Labrador is top-1.\n\n**After blur:** Labrador 29%, Beagle 20% … → the top-1 label stayed Labrador, but its score fell by **15 percentage points**. That outcome is ‘Gets rattled’.\n\nIf another label moved into first place, the outcome would be ‘Changes its mind’. If the same label stayed first and its score did not fall by 10 percentage points or more, it would ‘Hold its ground’. These numbers are made-up examples to explain the rules; your results come from the live model run.")
        st.caption("ImageNet is the 1,000-class label set MobileNetV3 was trained to recognize. STL-10 sample labels are shown for context; they are not used to score the model’s accuracy.")
    source = load_source_image("ai")
    if source is not None:
        source_id = digest_image(source)
        options = sorted({name for operations in TRANSFORMS.values() for name in operations})
        operation = st.selectbox("Transformation", options, key="ai_transform")
        st.caption(f"Intensity is set to **{difficulty}** in the Case controls sidebar. It changes how strongly the selected effect is applied.")
        altered = transform_image(source, operation, random.Random(23), difficulty=difficulty)
        original_column, altered_column = st.columns(2, gap="large")
        original_column.image(prepare_display(source, 560), caption="Original evidence", width="stretch")
        altered_column.image(prepare_display(altered, 560), caption=f"Transformation · {operation}", width="stretch")
        if max(source.size) <= 64:
            st.markdown('<div class="image-note">32 × 32 source image enlarged for inspection; the classifier receives the unchanged source image.</div>', unsafe_allow_html=True)
        forecast_options = [
            "Holds its ground · keeps the same top class",
            "Gets rattled · keeps its class but confidence falls by 10+ points",
            "Changes its mind · a different class takes the lead",
        ]
        guess = st.radio("Lock your forecast before inference", forecast_options, key="ai_guess")
        score, streak, best_streak = st.columns(3)
        score.metric("Showdown XP", st.session_state.ai_score)
        streak.metric("Current streak", st.session_state.ai_streak)
        best_streak.metric("Best streak", st.session_state.ai_best_streak)
        st.caption("Scoring: 100 XP for a correct call, plus 10 XP per consecutive correct round (up to +50). A missed forecast resets the current streak.")
        if st.button("Lock forecast · run the classifier", type="primary", key="run_ai"):
            try:
                with st.spinner("Running MobileNetV3 on CPU…"):
                    result_a, result_b = predict(source), predict(altered)
                same = result_a["top1"]["label"] == result_b["top1"]["label"]
                confidence_delta = result_b["top1"]["confidence"] - result_a["top1"]["confidence"]
                if not same:
                    outcome = forecast_options[2]
                elif confidence_delta <= -0.10:
                    outcome = forecast_options[1]
                else:
                    outcome = forecast_options[0]
                correct_call = outcome == guess
                st.session_state.ai_streak = st.session_state.ai_streak + 1 if correct_call else 0
                if correct_call:
                    st.session_state.ai_score += 100 + min(50, 10 * (st.session_state.ai_streak - 1))
                st.session_state.ai_best_streak = max(st.session_state.ai_best_streak, st.session_state.ai_streak)
                st.session_state.ai_result = {
                    "source_id": source_id, "operation": operation, "difficulty": difficulty,
                    "guess": guess, "outcome": outcome, "correct": correct_call,
                    "confidence_delta": confidence_delta, "a": result_a, "b": result_b,
                }
            except Exception as exc:
                st.error(f"Model inference failed: {exc}")
        result = st.session_state.ai_result
        current_config = result and result["source_id"] == source_id and result["operation"] == operation and result["difficulty"] == difficulty and result["guess"] == guess
        if current_config:
            if result["correct"]:
                st.success(f"Forecast nailed · {result['outcome']} · +{100 + min(50, 10 * (st.session_state.ai_streak - 1))} XP")
            else:
                st.warning(f"The model’s move: {result['outcome']}. Your forecast was: {result['guess']}.")
            x, y = st.columns(2)
            x.metric("Original · top-1 guess", result["a"]["top1"]["label"], f"{result['a']['top1']['confidence']:.1%} model score", help="Top-1 means the label with the highest score among the model’s 1,000 ImageNet classes.")
            y.metric("Transformed · top-1 guess", result["b"]["top1"]["label"], delta=f"{result['confidence_delta'] * 100:+.1f} percentage points", delta_color="normal", help=f"Transformed top-1 model score: {result['b']['top1']['confidence']:.1%}. Score change is transformed minus original. For example, 44% to 29% is −15 percentage points.")
            st.caption(f"Transformation: {operation} · intensity: {difficulty} · scores describe the model’s ranking, not verified accuracy.")
            left, right = st.columns(2)
            for column, title, prediction in [(left, "Original · top five", result["a"]), (right, "Transformed · top five", result["b"])]:
                with column:
                    st.markdown(f"**{title}**")
                    st.caption("The model’s five highest-scoring ImageNet labels for this image, from rank 1 downward.")
                    for rank, item in enumerate(prediction["topk"], 1):
                        st.progress(item["confidence"], text=f"#{rank} · {item['label']} · {item['confidence']:.1%} score")
            st.info("How the forecast was judged: a different top-1 label means ‘Changes its mind’. If top-1 stays the same but its score drops by at least 10 percentage points, it ‘Gets rattled’. Every other same-label result means ‘Holds its ground’.")
        elif result:
            st.info("Evidence or transformation changed. Lock a new forecast to start the next round.")


else:
    st.subheader("Live Object Hunt · YOLO26 camera lab")
    st.caption("Turn your camera into a live object detector. Choose a mission target, start the camera, and catch it on screen for 100 XP.")
    st.markdown('<div class="note"><b>Detection, not image classification:</b> YOLO26 draws boxes around supported objects in each frame. The standard COCO model includes person, remote, cell phone, bottle, cup, keyboard, mouse, and many more. It does not have a hand class; a hand will not be reported separately.</div>', unsafe_allow_html=True)
    target_labels = {
        "person": "Person", "remote": "Remote control", "cell phone": "Cell phone",
        "bottle": "Bottle", "cup": "Cup", "book": "Book", "keyboard": "Keyboard",
        "mouse": "Computer mouse", "laptop": "Laptop", "scissors": "Scissors",
        "sports ball": "Sports ball", "chair": "Chair",
    }
    target = st.selectbox("Mission target", list(target_labels), format_func=lambda item: target_labels[item], key="hunt_target")
    confidence = st.slider("Detection confidence threshold", 0.10, 0.90, 0.35, 0.05, help="Lower values show more candidate detections, including weaker ones.")
    st.caption("The browser streams camera frames to the machine running Streamlit. YOLO26n runs locally on CPU; frame rate depends on your computer.")
    if st.session_state.get("hunt_session") is None:
        if st.button("Load YOLO26 and open mission", type="primary", width="stretch"):
            try:
                with st.spinner("Loading YOLO26n weights… the first run downloads the model once."):
                    detector = load_yolo26()
                    st.session_state.hunt_session = LiveObjectHunt(detector, target, confidence)
                st.rerun()
            except Exception as exc:
                st.error(f"YOLO26 could not start: {exc}")
                st.info("Install the project dependencies with `python -m pip install -r requirements.txt`, then restart Streamlit.")
    else:
        hunt = st.session_state.hunt_session
        if hunt.target != target or hunt.confidence != confidence:
            if st.button("Start mission with these settings", type="primary"):
                st.session_state.hunt_session = LiveObjectHunt(hunt.model, target, confidence)
                st.rerun()
            st.info("Mission settings changed. Start a fresh mission to apply them.")
        else:
            try:
                from streamlit_webrtc import webrtc_streamer
                render_live_metrics(hunt)
                webrtc_streamer(
                    key=f"object_hunt_{target.replace(' ', '_')}",
                    media_stream_constraints={"video": True, "audio": False},
                    # Both peers are on localhost; avoid depending on a public STUN service.
                    rtc_configuration={"iceServers": []},
                    video_frame_callback=hunt.process_frame,
                    async_processing=True,
                    video_receiver_size=1,
                )
                if st.button("Reset mission", key="reset_hunt"):
                    st.session_state.hunt_session = LiveObjectHunt(hunt.model, target, confidence)
                    st.rerun()
            except ImportError:
                st.error("Live camera dependencies are not installed. Install `streamlit-webrtc` and `ultralytics` from requirements.txt, then restart the app.")


