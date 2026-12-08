import argparse
import tqdm
import importlib
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # suppress debug warning messages
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import wandb


WANDB_ENTITY = os.environ.get('WANDB_ENTITY', None)  # Can be set via environment variable
WANDB_PROJECT = 'vis_rlds'


parser = argparse.ArgumentParser()
parser.add_argument('dataset_name', help='name of the dataset to visualize')
args = parser.parse_args()

if WANDB_ENTITY is not None:
    render_wandb = True
    wandb.init(entity=WANDB_ENTITY,
               project=WANDB_PROJECT)
else:
    render_wandb = False


# create TF dataset
dataset_name = args.dataset_name
print(f"Visualizing data from dataset: {dataset_name}")
module = importlib.import_module(dataset_name)
ds = tfds.load(dataset_name, split='train')
ds = ds.shuffle(100)

# Create output directory for saved images
output_dir = f'visualizations/{dataset_name}'
os.makedirs(output_dir, exist_ok=True)
print(f"Saving visualizations to: {output_dir}")

# visualize episodes
for i, episode in enumerate(ds.take(5)):
    images = []
    for step in episode['steps']:
        images.append(step['observation']['image'].numpy())
    image_strip = np.concatenate(images[::4], axis=1)
    caption = step['language_instruction'].numpy().decode() + ' (temp. downsampled 4x)'

    if render_wandb:
        wandb.log({f'image_{i}': wandb.Image(image_strip, caption=caption)})
    else:
        fig = plt.figure(figsize=(15, 5))
        plt.imshow(image_strip)
        plt.title(caption)
        plt.axis('off')
        save_path = f'{output_dir}/episode_{i}.png'
        plt.savefig(save_path, bbox_inches='tight', dpi=100)
        plt.close(fig)
        print(f"Saved episode {i} visualization to {save_path}")

# visualize action and state statistics
actions, states = [], []
for episode in tqdm.tqdm(ds.take(500)):
    for step in episode['steps']:
        actions.append(step['action'].numpy())
        states.append(step['observation']['state'].numpy())
actions = np.array(actions)
states = np.array(states)
action_mean = actions.mean(0)
state_mean = states.mean(0)

def vis_stats(vector, vector_mean, tag):
    assert len(vector.shape) == 2
    assert len(vector_mean.shape) == 1
    assert vector.shape[1] == vector_mean.shape[0]

    n_elems = vector.shape[1]
    fig = plt.figure(tag, figsize=(5*n_elems, 5))
    for elem in range(n_elems):
        plt.subplot(1, n_elems, elem+1)
        plt.hist(vector[:, elem], bins=20)
        plt.title(f'{tag}[{elem}] mean={vector_mean[elem]:.4f}')

    if render_wandb:
        wandb.log({tag: wandb.Image(fig)})
    
    return fig

action_fig = vis_stats(actions, action_mean, 'action_stats')
state_fig = vis_stats(states, state_mean, 'state_stats')

if render_wandb:
    wandb.finish()
else:
    # Save statistics plots
    action_fig.savefig(f'{output_dir}/action_stats.png', bbox_inches='tight', dpi=100)
    plt.close(action_fig)
    print(f"Saved action statistics to {output_dir}/action_stats.png")
    
    state_fig.savefig(f'{output_dir}/state_stats.png', bbox_inches='tight', dpi=100)
    plt.close(state_fig)
    print(f"Saved state statistics to {output_dir}/state_stats.png")
    
    print(f"\nAll visualizations saved to: {output_dir}/")
    print("You can view them with:")
    print(f"  ls -lh {output_dir}/")


