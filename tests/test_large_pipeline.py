"""Integration invariants for the disk-backed 32M experiment path."""

from pathlib import Path
import shutil
import uuid
import unittest

import numpy as np
import pandas as pd
import torch

from large_data import prepare_data
from evaluation import fast_user_ndcg, bootstrap_difference, predict
from metrics import per_user_ndcg
from models import OrdinalRecommender
from training import fit_minibatch
from run_experiments import save_model, restore_model


class LargePipelineTests(unittest.TestCase):
    def setUp(self):
        scratch=Path(__file__).resolve().parents[1]/".cache"/"test-tmp"
        scratch.mkdir(parents=True,exist_ok=True)
        self.temp_path=scratch / uuid.uuid4().hex
        self.temp_path.mkdir()
        self.root=self.temp_path/"data";self.root.mkdir()
        rows=[(u,m,((u+m)%10+1)/2,100*u+20-m)
              for u in range(1,5) for m in range(1,11)]
        pd.DataFrame(rows,columns=["userId","movieId","rating","timestamp"]).to_csv(self.root/"ratings.csv",index=False)
        pd.DataFrame({"movieId":range(1,12),"title":["Example (2000)"]*11,"genres":["Drama"]*11}).to_csv(self.root/"movies.csv",index=False)

    def tearDown(self):
        # Release all memmaps before Windows removes the temporary directory.
        import gc
        gc.collect()
        expected=Path(__file__).resolve().parents[1]/".cache"/"test-tmp"
        if self.temp_path.resolve().parent != expected.resolve():
            raise RuntimeError("Refusing cleanup outside test workspace")
        shutil.rmtree(self.temp_path)

    def test_complete_disjoint_reproducible_cached_split(self):
        first=prepare_data(self.root)
        self.assertIsInstance(first.users,np.memmap)
        partitions=[set(first.train),set(first.validation),set(first.test)]
        self.assertEqual(len(set.union(*partitions)),40)
        self.assertFalse(partitions[0]&partitions[1] or partitions[1]&partitions[2] or partitions[0]&partitions[2])
        for part in [first.train,first.validation,first.test]:
            self.assertEqual(len(np.unique(first.users[part])),4)
        second=prepare_data(self.root)
        np.testing.assert_array_equal(first.train,second.train)
        self.assertTrue(first.manifest["is_full_dataset"])
        self.assertEqual(first.train_item_counts[-1],0)

    def test_temporal_ordering_is_within_each_user(self):
        data=prepare_data(self.root,strategy="temporal")
        for user in range(4):
            times=[data.timestamps[idx[data.users[idx]==user]] for idx in [data.train,data.validation,data.test]]
            self.assertLessEqual(times[0].max(),times[1].min())
            self.assertLessEqual(times[1].max(),times[2].min())

    def test_subset_is_explicitly_labelled(self):
        data=prepare_data(self.root,max_users=2)
        self.assertFalse(data.manifest["is_full_dataset"])
        self.assertEqual(len(data.user_ids),2)
        self.assertEqual(data.manifest["source_rows"],40)
        self.assertEqual(data.manifest["used_rows"],20)

    def test_training_does_not_read_test_targets(self):
        from dataclasses import replace
        data=prepare_data(self.root)
        changed_ratings=np.array(data.ratings)
        changed_ratings[data.test]=5.5-changed_ratings[data.test]
        modified=replace(data,ratings=changed_ratings)
        states=[]
        for candidate in [data,modified]:
            torch.manual_seed(23)
            model=OrdinalRecommender(4,11,1)
            fit_minibatch(model,candidate,epochs=2,batch_size=8,seed=17)
            states.append({key:value.detach().clone() for key,value in model.state_dict().items()})
        for key in states[0]:
            torch.testing.assert_close(states[0][key],states[1][key],atol=0,rtol=0)

    def test_bad_checksum_is_rejected(self):
        (self.root/"checksums.txt").write_text("0000 ratings.csv\n",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"checksum"):
            prepare_data(self.root)

    def test_duplicate_rating_is_rejected(self):
        ratings=pd.read_csv(self.root/"ratings.csv")
        ratings=pd.concat([ratings.iloc[:1],ratings],ignore_index=True)
        ratings.to_csv(self.root/"ratings.csv",index=False)
        with self.assertRaisesRegex(ValueError,"unique"):
            prepare_data(self.root)

    def test_minibatch_checkpoint_roundtrip_and_test_independence(self):
        data=prepare_data(self.root)
        torch.manual_seed(4)
        model=OrdinalRecommender(4,11,2)
        fit_minibatch(model,data,epochs=2,batch_size=8,seed=9)
        first=predict(model,data,data.test,batch_size=3)
        checkpoint=self.temp_path/"model.npz"
        save_model(checkpoint,model)
        restored=restore_model(checkpoint,OrdinalRecommender(4,11,2))
        second=predict(restored,data,data.test,batch_size=5)
        np.testing.assert_allclose(first["scores"],second["scores"],rtol=1e-6)
        self.assertIn(model.best_epoch,[1,2])
        with torch.no_grad():
            torch.testing.assert_close(model.movie_bias.weight[10],torch.zeros(1),atol=0,rtol=0)


class FastRankingTests(unittest.TestCase):
    def test_matches_reference_with_ties_and_shuffled_rows(self):
        rng=np.random.default_rng(13)
        users=np.repeat([2,7,9],[7,11,3])
        ratings=rng.integers(1,11,len(users))/2
        scores=rng.integers(0,4,len(users)).astype(float)
        permutation=rng.permutation(len(users))
        for k in [1,5,20]:
            expected=per_user_ndcg(users,ratings,scores,k).sort_index()
            ids,actual=fast_user_ndcg(users[permutation],ratings[permutation],scores[permutation],k)
            np.testing.assert_array_equal(ids,expected.index.to_numpy())
            np.testing.assert_allclose(actual,expected.to_numpy(),rtol=1e-12)

    def test_bootstrap_constant_paired_effect(self):
        result=bootstrap_difference(np.ones(20),np.ones(20)+.1,draws=100)
        np.testing.assert_allclose(result["ci95"],[.1,.1])


if __name__=="__main__":
    unittest.main()
