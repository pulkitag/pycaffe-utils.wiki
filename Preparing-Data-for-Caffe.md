## LMDB Generation

```python

import my_pycaffe_io as mpio
perm = np.random.permutation(100)
imDb     = mpio.DbSaver('/path/to/image_file')
lbDb      = mpio.DbSaver('/path/to/label_file')
#Adding images in batches
for b in range(0,100,10):
   #Get images and labels somehow
  imDb.add_batch(ims, svIdx=perm[b:b+10])
  lbDb.add_batch(lbs, svIdx=perm[b:b+10])
```