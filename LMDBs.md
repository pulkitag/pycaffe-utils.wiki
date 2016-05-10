#Dealing with LMDBs
```python
import my_pycaffe_io as mpio
db = mpio.DbReader(dbName)
```

### Reading all the keys
```python
keys = db.get_key_all()
```

### Read the value of a certain key
```python
#By default we get a value and label as the output
val, label = db.read_key(key)
```

##Initialize multiple DBs