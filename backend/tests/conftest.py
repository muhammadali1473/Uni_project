"""Test configuration. Env vars are set BEFORE the app is imported so tests use an isolated temp data dir + SQLite DB."""
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="intellirag_test_"))
os.environ["DATA_DIR"] = str(_TMP)
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["XAI_API_KEY"] = ""
os.environ["TAVILY_API_KEY"] = ""
os.environ["RATE_LIMIT_PER_MINUTE"] = "100000"

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def tmp_dir() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def embedder():
    """Real sentence-transformer. Skips (with the reason) if the model cannot be loaded, e.g. offline."""
    try:
        from app.services.embedding_service import get_embedding_service

        return get_embedding_service()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Embedding model could not be loaded (offline / not downloaded): {exc}")


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


ML_CORPUS = {
    "Machine Learning": [
        "Supervised learning trains a model on labelled examples to predict outputs for new inputs using regression and classification.",
        "Gradient descent minimises a loss function by iteratively updating model parameters during training of supervised models.",
        "Overfitting happens when a model memorises the training data; regularisation and cross validation help generalisation.",
        "Decision trees and random forests are supervised learning algorithms evaluated with accuracy precision recall and F1 score.",
        "Feature engineering and hyperparameter tuning improve the performance of machine learning classifiers on tabular data.",
        "Unsupervised learning finds structure in unlabelled data using clustering algorithms such as k-means and dimensionality reduction.",
    ],
    "Computer Vision": [
        "Convolutional neural networks detect edges and shapes in images and are used for image classification and object detection.",
        "Image segmentation assigns a label to every pixel; object detectors predict bounding boxes in photographs and video frames.",
        "Computer vision systems use cameras and pixel data, applying filters, convolutions and pooling layers to recognise faces.",
        "Optical character recognition converts scanned images of text into machine readable characters using image processing.",
        "Data augmentation such as flipping, cropping and rotating images improves the robustness of visual recognition models.",
        "Video analysis tracks objects across frames using optical flow, detection and image features extracted from pixels.",
    ],
    "Programming": [
        "A Python function is defined with the def keyword and can return values; loops and conditionals control program flow.",
        "Object oriented programming uses classes, inheritance and encapsulation to organise source code into reusable modules.",
        "Debugging a program involves reading stack traces, using breakpoints and writing unit tests for each function.",
        "Version control with git lets developers branch, commit and merge code changes in a repository collaboratively.",
        "Compilers translate source code into machine code; interpreters execute statements line by line at runtime.",
        "Data structures like lists, dictionaries and sets have different time complexity for insertion, lookup and deletion.",
    ],
}
