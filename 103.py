import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.training import train_state
import optax
import numpy as np
import pickle
import os

class CIFARModel(nn.Module):
    num_classes: int = 10
    
    @nn.compact
    def __call__(self, x):
        x = nn.Conv(32, (3, 3))(x)
        x = nn.relu(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        
        x = nn.Conv(64, (3, 3))(x)
        x = nn.relu(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        
        x = nn.Conv(128, (3, 3))(x)
        x = nn.relu(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(256)(x)
        x = nn.relu(x)
        x = nn.Dense(self.num_classes)(x)
        return x

def load_data():
    data_dir = "/mnt/c/Users/admin/Downloads/cifar-10-python/cifar-10-batches-py"
    train_files = ['data_batch_1', 'data_batch_2', 'data_batch_3', 'data_batch_4', 'data_batch_5']
    
    train_images = []
    train_labels = []
    
    for file_name in train_files:
        with open(os.path.join(data_dir, file_name), 'rb') as f:
            batch = pickle.load(f, encoding='bytes')
        images = batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = batch[b'labels']
        train_images.append(images)
        train_labels.append(labels)
    
    train_images = np.concatenate(train_images)
    train_labels = np.concatenate(train_labels)
    
    with open(os.path.join(data_dir, 'test_batch'), 'rb') as f:
        test_batch = pickle.load(f, encoding='bytes')
    test_images = test_batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_labels = np.array(test_batch[b'labels'])
    
    return (train_images, train_labels), (test_images, test_labels)

def prepare_data(train_data, test_data):
    train_images, train_labels = train_data
    test_images, test_labels = test_data
    
    train_images = train_images.astype(np.float32) / 255.0
    test_images = test_images.astype(np.float32) / 255.0
    
    train_images = jnp.array(train_images)
    train_labels = jnp.array(train_labels, dtype=jnp.int32)
    test_images = jnp.array(test_images)
    test_labels = jnp.array(test_labels, dtype=jnp.int32)
    
    return (train_images, train_labels), (test_images, test_labels)

def make_train_state(rng, learning_rate=0.001):
    model = CIFARModel()
    dummy = jnp.ones([1, 32, 32, 3])
    params = model.init(rng, dummy)['params']
    tx = optax.adam(learning_rate)
    return train_state.TrainState.create(
        apply_fn=model.apply, params=params, tx=tx
    )

@jax.jit
def train_step(state, images, labels):
    def loss_fn(params):
        logits = state.apply_fn({'params': params}, images)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
        return loss
    
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss

def get_accuracy(params, apply_fn, images, labels):
    logits = apply_fn({'params': params}, images)
    predicted = jnp.argmax(logits, axis=-1)
    return jnp.mean(predicted == labels)

def main():
    train_data, test_data = load_data()
    (train_images, train_labels), (test_images, test_labels) = prepare_data(train_data, test_data)
    
    rng = jax.random.PRNGKey(42)
    state = make_train_state(rng, learning_rate=0.001)
    
    batch_size = 128
    num_epochs = 20
    num_samples = train_images.shape[0]
    steps_per_epoch = num_samples // batch_size
    
    for epoch in range(num_epochs):
        perm = jax.random.permutation(jax.random.PRNGKey(epoch), num_samples)
        train_images = train_images[perm]
        train_labels = train_labels[perm]
        
        epoch_loss = 0
        for step in range(steps_per_epoch):
            start = step * batch_size
            end = start + batch_size
            batch_images = train_images[start:end]
            batch_labels = train_labels[start:end]
            
            state, loss = train_step(state, batch_images, batch_labels)
            epoch_loss += loss
        
        train_acc = get_accuracy(state.params, state.apply_fn, train_images[:1000], train_labels[:1000])
        test_acc = get_accuracy(state.params, state.apply_fn, test_images[:1000], test_labels[:1000])
        
        print(f"Epoch {epoch+1}, Loss: {epoch_loss/steps_per_epoch:.4f}, Train: {train_acc:.4f}, Test: {test_acc:.4f}")
        
        if test_acc > 0.5:
            print(f"Done! Test accuracy: {test_acc:.4f}")
            break
    
    final_acc = get_accuracy(state.params, state.apply_fn, test_images, test_labels)
    print(f"Final test accuracy: {final_acc:.4f}")

if __name__ == "__main__":
    main()