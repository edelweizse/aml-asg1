import numpy as np
from src.config import SEED
from src.nn.layers.dropout import Dropout
from src.nn.gradcheck import check_layer_grads

def test_dropout_prsrv_exp_val_in_tr_and_is_idnt_in_ev():
    rng = np.random.default_rng(SEED)
    x = np.ones((5000, 20), dtype=np.float64)
    drop = Dropout(p=0.4, rng=rng)

    drop.train()
    out_train = drop.forward(x)
    assert np.isclose(out_train.mean(), 1.0, atol=1e-2)

    drop.eval()
    out_eval = drop.forward(x)
    assert np.array_equal(out_eval, x)

def test_dropout_gradcheck_w_fixed_mask():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(5, 8))
    drop = Dropout(p=0.3, rng=rng)
    drop.fixed_mask = (rng.random(x.shape) >= 0.3).astype(np.float64)
    res = check_layer_grads(drop, x, rng=rng)
    assert res['input'][0] < 1e-5
    