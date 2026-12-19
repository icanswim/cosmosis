"""Unit tests for dataset.py, model.py, and learning.py using standard-library unittest.

Run directly inside a JupyterLab cell with:
    %run test_engine.py
"""

from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import AsTensor, CDataset, Encoder, Pad1d, SKDataset, TDataset, split_dataset
from learning import Trainer, make_metric
from model import CausalSelfAttention, FFNet, GPT, TransformerBlock, conv_unit


class _DummyDictDataset(CDataset):
    def load_data(self, n: int = 12):
        return {
            i: {
                "f1": np.array([float(i)], dtype=np.float32),
                "f2": np.array([float(i * 2), float(i * 3)], dtype=np.float32),
                "cat": np.array(["a", "b"]),
                "target": np.array([float(i % 2)], dtype=np.float32),
            }
            for i in range(n)
        }


class TestDataset(unittest.TestCase):
    def test_cdataset_grouping_transforms_and_pickle(self):
        enc = Encoder({"a": 1, "b": 2})
        ds = _DummyDictDataset(
            input_dict={"X": ["f1", "f2"], "cat": ["cat"], "y": ["target"]},
            transforms={
                "f1": [AsTensor("float32")],
                "f2": [AsTensor("float32")],
                "cat": [Pad1d(4, value="0"), enc, AsTensor("int64")],
                "target": [AsTensor("float32")],
            },
            n=6,
        )
        sample = ds[0]
        self.assertEqual(tuple(sample["X"].shape), (3,))
        self.assertEqual(sample["cat"].tolist(), [1, 2, 0, 0])
        self.assertEqual(sample["cat"].dtype, torch.int64)

        with tempfile.TemporaryDirectory() as tmp:
            pkl_path = Path(tmp) / "cache.pkl"
            ds.save_pickle(ds.ds, pkl_path)
            self.assertEqual(len(ds.load_pickle(pkl_path)), 6)

    def test_split_dataset_deterministic_and_isolated(self):
        base = TensorDataset(torch.arange(100))
        random.seed(123)
        expected_rand = random.random()

        random.seed(123)
        s1 = split_dataset(base, splits=(0.7, 0.15), seed=88)
        s2 = split_dataset(base, splits=(0.7, 0.15), seed=88)
        self.assertEqual(random.random(), expected_rand)
        self.assertEqual([len(p) for p in s1], [70, 15, 15])
        self.assertEqual(s1[0].indices, s2[0].indices)

    def test_encoder_roundtrip_and_no_shared_default(self):
        e1 = Encoder({"x": 1})
        e2 = Encoder()
        self.assertNotIn("x", e2.vocab)
        ids = e1(["x", "0", "x"])
        self.assertEqual(ids.tolist(), [1, 0, 1])
        self.assertEqual(e1.decode(ids), ["x", "0", "x"])

    def test_tdataset_windows(self):
        ds = TDataset(tokens=list(range(20)), d_seq=5)
        self.assertEqual(len(ds), 15)
        item = ds[0]
        self.assertEqual(item["tokens"].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(item["y"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(item["position"].tolist(), [0, 1, 2, 3, 4])

    def test_skdataset_alignment(self):
        ds = SKDataset(
            dataset="make_regression",
            sk_param={"n_samples": 10, "n_features": 4, "random_state": 0},
        )
        self.assertEqual(len(ds), 10)
        self.assertEqual(ds[0]["X"].shape, (4,))
        self.assertEqual(ds[0]["y"].shape, (1,))


class TestModel(unittest.TestCase):
    def test_cmodel_embeddings_registered_and_trainable(self):
        model = FFNet(
            in_channels=3 + 4,
            hidden=8,
            out_channels=2,
            preset="simple",
            embed_param={"cat": (6, 4, 0, True)},
            flatten_embeddings=True,
        )
        self.assertIn("embeddings.cat.weight", model.state_dict())
        self.assertTrue(any(p is model.embeddings["cat"].weight for p in model.parameters()))

        batch = {
            "X": torch.randn(4, 3),
            "cat": torch.randint(0, 6, (4,)),
            "y": torch.zeros(4, dtype=torch.long),
        }
        self.assertEqual(tuple(model(batch).shape), (4, 2))

    def test_cmodel_adapt_and_conv_unit(self):
        model = FFNet(in_channels=4, hidden=8, out_channels=2, preset="simple")
        model.adapt(in_features=6, out_features=4, dropout=0.1)
        self.assertEqual(tuple(model(torch.randn(5, 6)).shape), (5, 2))

        conv = conv_unit(3, 8, activation="ReLU", pool=(2, 2, 0), dropout=0.1)
        self.assertEqual(tuple(conv(torch.randn(2, 3, 16, 16)).shape), (2, 8, 8, 8))

    def test_gpt_forward_weight_tying_and_generate(self):
        gpt = GPT(vocab_size=32, block_size=12, n_layer=2, n_head=2, d_model=16, dropout=0.0)
        self.assertIs(gpt.token_emb.weight, gpt.lm_head.weight)

        tokens = torch.randint(0, 32, (2, 6))
        self.assertEqual(tuple(gpt({"tokens": tokens}).shape), (2, 32, 6))

        gpt.train()
        generated = gpt.generate(tokens[:, :3], max_new_tokens=5, temperature=0.8, top_k=5)
        self.assertEqual(tuple(generated.shape), (2, 8))
        self.assertTrue(torch.equal(generated[:, :3], tokens[:, :3]))
        self.assertTrue(gpt.training)

    def test_attention_and_block(self):
        attn = CausalSelfAttention(d_model=16, n_head=4)
        block = TransformerBlock(d_model=16, n_head=4)
        x = torch.randn(2, 5, 16)
        self.assertEqual(tuple(attn(x).shape), (2, 5, 16))
        self.assertEqual(tuple(block(x).shape), (2, 5, 16))


class TestLearning(unittest.TestCase):
    def test_trainer_fit_predict_save_load(self):
        ds = SKDataset(
            input_dict={"X": ["X"], "y": ["y"]},
            transforms={"X": [AsTensor("float32")], "y": [AsTensor("float32")]},
            dataset="make_regression",
            sk_param={"n_samples": 40, "n_features": 6, "noise": 0.1, "random_state": 0},
        )
        train_ds, val_ds, test_ds = split_dataset(ds, splits=(0.6, 0.2), seed=42)
        train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=4)
        test_loader = DataLoader(test_ds, batch_size=3)

        model = FFNet(in_channels=6, hidden=16, out_channels=1, preset="funnel")
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trainer = Trainer(
                model=model,
                criterion=nn.MSELoss(),
                optimizer=opt,
                scheduler=sched,
                metric_fn=make_metric("r2_score"),
                device="cpu",
                log_dir=tmp_path,
            )

            result = trainer.fit(train_loader, val_loader, test_loader, epochs=2)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(result["history"]), 2)
            self.assertTrue(np.isfinite(result["test_loss"]))

            preds = trainer.predict(test_loader)
            self.assertEqual(tuple(preds.shape), (len(test_ds), 1))

            ckpt = trainer.save(tmp_path / "weights.pth")
            hist_csv = trainer.save_history()
            self.assertTrue(ckpt.exists())
            self.assertTrue(hist_csv.exists())

            fresh_model = FFNet(in_channels=6, hidden=16, out_channels=1, preset="funnel")
            fresh_trainer = Trainer(model=fresh_model, device="cpu")
            fresh_trainer.load(ckpt)
            self.assertTrue(torch.allclose(fresh_trainer.predict(test_loader), preds))

    def test_trainer_empty_loader_and_accuracy_metric(self):
        empty_loader = DataLoader(
            TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long)), batch_size=4
        )
        model = FFNet(in_channels=4, hidden=8, out_channels=3, preset="simple")
        trainer = Trainer(model=model, criterion=nn.CrossEntropyLoss(), device="cpu")
        loss, score = trainer.run_epoch(empty_loader, train=False)
        self.assertTrue(np.isnan(loss))
        self.assertIsNone(score)

        acc = make_metric("accuracy_score")
        logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0]])
        targets = torch.tensor([0, 1, 1])
        self.assertAlmostEqual(acc(logits, targets), 2 / 3, places=6)


def run_tests() -> unittest.TestResult:
    """Run all tests cleanly inside a Jupyter notebook without exiting the kernel."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    return unittest.TextTestRunner(verbosity=2).run(suite)


if __name__ == "__main__":
    unittest.main(argv=["first-arg-is-ignored"], exit=False, verbosity=2)