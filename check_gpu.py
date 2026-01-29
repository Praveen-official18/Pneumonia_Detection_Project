import tensorflow as tf

print("🔎 Checking GPU availability...")
print(tf.config.list_physical_devices('GPU'))
