"""Prompt templates shared by data preparation, generation and the app.

The system prompt and the user prompt must be identical in every stage,
otherwise the fine-tuned model is evaluated on prompts it never saw.
"""

SYSTEM_PROMPT = """
أنت مساعد متخصص في توليد الشعر العربي الفصيح.
اكتب بلغة عربية سليمة وبأسلوب شعري مناسب.
احترم التعليمات المتعلقة بالبحر الشعري والعصر والموضوع وعدد الأبيات.
لا تضف شروحات خارج النص الشعري.
""".strip()

# Themes, meters and lengths offered in the test set and in the Gradio app.
THEMES = ["الغزل والحب", "المدح", "الرثاء", "الدين", "الوطن", "الحكمة", "الطبيعة"]
METERS = ["الطويل", "الكامل", "البسيط", "الوافر"]          # used by the 20 test cases
APP_METERS = METERS + ["الخفيف", "الرجز", "الرمل", "المتقارب"]  # offered in the Gradio app
VERSE_COUNTS = [4, 8, 12]


def build_prompt(theme, meter, n, poet=None, era=None):
    """Build the user instruction for one poem.

    Args:
        theme: requested theme (Arabic label), or None/"عامة" to omit it.
        meter: requested meter (Arabic name, e.g. "الطويل").
        n: requested number of verses.
        poet: optional reference poet (used in half of the training examples).
        era: optional era (used in half of the training examples).

    Returns:
        The instruction text, one requirement per line.
    """
    parts = [
        "اكتب قصيدة عربية فصيحة بأسلوب شعري تقليدي.",
        f"حاول مراعاة البحر الشعري: {meter}.",
        f"عدد الأبيات: {n}.",
    ]
    if theme and theme != "عامة":
        parts.append(f"الموضوع: {theme}.")
    if poet:
        parts.append(f"الشاعر المرجعي: {poet}.")
    if era and era != "غير محدد":
        parts.append(f"العصر: {era}.")
    parts.append("اكتب القصيدة فقط دون أي شرح إضافي.")
    return "\n".join(parts)


def build_messages(user_prompt, system_prompt=SYSTEM_PROMPT):
    """Wrap a user instruction in the chat format expected by Llama 3 Instruct."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# ---------------------------------------------------------------------------
# Story mode (short Arabic stories): the second text type allowed by the brief
# ---------------------------------------------------------------------------
STORY_SYSTEM_PROMPT = """
أنت كاتب متخصص في القصة العربية القصيرة.
اكتب بلغة عربية فصحى سليمة وواضحة.
احترم الموضوع والأسلوب والطول المطلوب.
لا تضف شروحات أو تعليقات خارج نص القصة.
""".strip()

STORY_STYLES = ["كلاسيكي", "حديث"]                 # classical / modern prose
STORY_LENGTHS = {"قصيرة": 150, "متوسطة": 300, "طويلة": 500}   # target words


def build_story_prompt(theme, style, words):
    """Build the user instruction for one short story.

    Args:
        theme: requested theme (Arabic label, same list as the poems).
        style: "كلاسيكي" (classical prose) or "حديث" (modern prose).
        words: target length in words (150, 300 or 500).

    Returns:
        The instruction text, one requirement per line.
    """
    return "\n".join([
        "اكتب قصة قصيرة باللغة العربية الفصحى.",
        f"الموضوع: {theme}.",
        f"الأسلوب: {style}.",
        f"الطول: حوالي {words} كلمة.",
        "ابدأ بعنوان قصير في السطر الأول، ثم اكتب القصة في فقرات.",
        "اكتب القصة فقط دون أي شرح إضافي.",
    ])

