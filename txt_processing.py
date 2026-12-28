
import os
import re
import nltk
from nltk.corpus import stopwords

# Use a writable directory on Windows and Vercel
if os.name == "nt":
    NLTK_DATA_DIR = os.path.join(
        os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
        "nltk_data"
    )
else:
    NLTK_DATA_DIR = "/tmp/nltk_data"

os.makedirs(NLTK_DATA_DIR, exist_ok=True)

if NLTK_DATA_DIR not in nltk.data.path:
    nltk.data.path.insert(0, NLTK_DATA_DIR)


def ensure_stopwords():
    try:
        stopwords.words("english")
    except LookupError:
        success = nltk.download(
            "stopwords",
            download_dir=NLTK_DATA_DIR,
            quiet=True
        )
        if not success:
            raise RuntimeError("Failed to download NLTK stopwords")


ensure_stopwords()


def preprocess(txt):
    """
    Preprocess a list of resume texts.

    :param txt: list containing texts
    :return: preprocessed list of texts
    """
    sw = set(stopwords.words("english"))
    p_txt = []

    for resume in txt:
        text = re.sub(r"\s+", " ", resume)
        text = re.sub(r"[^a-zA-Z\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        text = text.split()
        text = [word for word in text if word.lower() not in sw]
        text = [word.lower() for word in text]
        p_txt.append(" ".join(text))

    return p_txt
