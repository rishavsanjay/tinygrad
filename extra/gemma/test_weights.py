"""Check the transposed kernel inputs against all source matrix rows."""
import os, unittest
from collections import Counter
from pathlib import Path
import numpy as np
from extra.gemma.model import Weights


class TestPackedWeights(unittest.TestCase):
  @unittest.skipUnless(os.getenv('GEMMA_WEIGHTS'), 'set GEMMA_WEIGHTS to the model directory')
  def test_packed_projections(self):
    model = Weights(Path(os.environ['GEMMA_WEIGHTS']))
    count = Counter()
    for name, (kind, shape, _, _) in model.info.items():
      if '.layers.' not in name or kind == 'FLOAT32': continue
      n, k = shape
      if kind == 'INT4':
        words, scales = model.int4(name)
        v = words.T.copy().view(np.int8).reshape(n, k//8, 4)
        raw = np.concatenate((v << 4 >> 4, v >> 4), axis=2).reshape(n, k)
      else:
        w, scales = model.int8(name)
        raw = w.view('f').T.copy().T.copy().view(np.int8)
      np.testing.assert_array_equal(raw * scales[:, None], model.read(name), err_msg=name)
      count[kind] += 1
    self.assertEqual(count, {'INT4': 216, 'INT8': 112})
