import numpy as np

from src.config import SEED
from src.nn.gradcheck import check_layer_grads
from src.nn.layers.batchnorm1d import BatchNorm1d


def test_bn1d_train_eval_gradcheck():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(8, 6))
    bn = BatchNorm1d(6, dtype=np.float64)
    bn.gamma.value = rng.normal(1.0, 0.25, size=(6,))
    bn.beta.value = rng.normal(0.0, 0.25, size=(6,))

    res_train = check_layer_grads(bn, x, rng=rng)
    print("BN1d train", res_train)
    assert all(rel < 1e-5 for rel, _ in res_train.values())

    bn.eval()
    res_eval = check_layer_grads(bn, x, rng=rng)
    print("BN1d eval", res_eval)
    assert all(rel < 1e-5 for rel, _ in res_eval.values())
