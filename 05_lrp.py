# %% Imports
import os
import copy
import random
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")  # save figures to files instead of opening windows
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

# %% Settings
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("CUDA available:", torch.cuda.is_available(), "| using:", device)

TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
IMG_SIZE = 224
EPOCHS = 15
LR = 1e-4
WEIGHTS_FILE = "brain_vgg16.pth"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# %% Load data
tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])
train_dataset = torchvision.datasets.ImageFolder(root=TRAIN_ROOT, transform=tf)
test_dataset = torchvision.datasets.ImageFolder(root=TEST_ROOT, transform=tf)
class_names = train_dataset.classes
print("Classes:", class_names)
print("Train images:", len(train_dataset), "| Test images:", len(test_dataset))


# %% Build the model
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        # Replace output layer according to our problem (4 classes)
        in_feats = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_feats, 4)

    def forward(self, x):
        return self.vgg16(x)


model = CNNModel().to(device)


# %% Train (only the classifier layers; conv layers stay frozen = fast on CPU)
def extract_features(ds):
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
    feats, labs = [], []
    with torch.no_grad():
        for n, (x, y) in enumerate(loader):
            f = model.vgg16.avgpool(model.vgg16.features(x.to(device)))
            feats.append(torch.flatten(f, 1).cpu())
            labs.append(y)
            if n % 10 == 0:
                print(f"  feature extraction: batch {n + 1}/{len(loader)}")
    return torch.cat(feats), torch.cat(labs)


if os.path.exists(WEIGHTS_FILE):
    print("Found saved weights, skipping training:", WEIGHTS_FILE)
    model.load_state_dict(torch.load(WEIGHTS_FILE, map_location=device))
else:
    print("Extracting features from training images (one pass, may take several minutes on CPU)...")
    model.eval()
    train_feats, train_labels = extract_features(train_dataset)

    clf = model.vgg16.classifier
    clf.train()
    optimizer = optim.Adam(clf.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss()
    feat_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_feats, train_labels),
        batch_size=64, shuffle=True)

    for epoch in range(EPOCHS):
        total, n_batches = 0.0, 0
        for xb, yb in feat_loader:
            optimizer.zero_grad()
            loss = ce(clf(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item(); n_batches += 1
        print(f"Epoch {epoch + 1}/{EPOCHS} - loss: {total / n_batches:.4f}")

    torch.save(model.state_dict(), WEIGHTS_FILE)
    print("Saved weights to", WEIGHTS_FILE)

for p in model.parameters():
    p.requires_grad = True
model.eval()


# %% Evaluate on the full test set
def predict_all(ds):
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
    probs, labs = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(F.softmax(model(x.to(device)), dim=1).cpu())
            labs.append(y)
    return torch.cat(probs).numpy(), torch.cat(labs).numpy()


print("Evaluating on the test set...")
all_probs, all_labels = predict_all(test_dataset)
all_preds = all_probs.argmax(1)
accuracy = (all_preds == all_labels).mean()
print(f"Test accuracy: {accuracy:.4f}")

report = classification_report(all_labels, all_preds, target_names=class_names, digits=3)
print(report)
with open(os.path.join(OUT_DIR, "classification_report.txt"), "w") as f:
    f.write(f"Test accuracy: {accuracy:.4f}\n\n{report}")

cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", xticks_rotation=30)
plt.title("Confusion matrix (test set)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=200)
plt.close()

# Clinical error analysis: tumour vs no tumour
no_t = class_names.index("no_tumor")
is_tumor_true = all_labels != no_t
is_tumor_pred = all_preds != no_t
false_neg = int((is_tumor_true & ~is_tumor_pred).sum())   # tumour missed
false_pos = int((~is_tumor_true & is_tumor_pred).sum())   # healthy flagged
print(f"Tumour missed as 'no_tumor' (false negatives): {false_neg} / {int(is_tumor_true.sum())}")
print(f"Healthy flagged as tumour (false positives):   {false_pos} / {int((~is_tumor_true).sum())}")
with open(os.path.join(OUT_DIR, "clinical_errors.txt"), "w") as f:
    f.write(f"False negatives (tumour predicted as no_tumor): {false_neg} / {int(is_tumor_true.sum())}\n")
    f.write(f"False positives (no_tumor predicted as tumour): {false_pos} / {int((~is_tumor_true).sum())}\n")


# %% Layerwise relevance propagation for VGG16
# Source: https://git.tu-berlin.de/gmontavon/lrp-tutorial
# http://iphome.hhi.de/samek/pdf/MonXAI19.pdf

def new_layer(layer, g):
    """Clone a layer and pass its parameters through the function g."""
    layer = copy.deepcopy(layer)
    try: layer.weight = torch.nn.Parameter(g(layer.weight))
    except AttributeError: pass
    try: layer.bias = torch.nn.Parameter(g(layer.bias))
    except AttributeError: pass
    return layer


def dense_to_conv(layers):
    """Converts a dense layer to a conv layer."""
    newlayers = []
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            newlayer = None
            if i == 0:
                m, n = 512, layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 7)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 7, 7))
            else:
                m, n = layer.weight.shape[1], layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 1)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 1, 1))
            newlayer.bias = nn.Parameter(layer.bias)
            newlayers += [newlayer]
        else:
            newlayers += [layer]
    return newlayers


def get_linear_layer_indices(model):
    offset = len(model.vgg16._modules['features']) + 1
    indices = []
    for i, layer in enumerate(model.vgg16._modules['classifier']):
        if isinstance(layer, nn.Linear):
            indices.append(i)
    return [offset + val for val in indices]


def apply_lrp_on_vgg16(model, image):
    image = torch.unsqueeze(image, 0).to(device)
    # Step 1: extract layers
    layers = list(model.vgg16._modules['features']) \
        + [model.vgg16._modules['avgpool']] \
        + dense_to_conv(list(model.vgg16._modules['classifier']))
    linear_layer_indices = get_linear_layer_indices(model)

    # Step 2: forward pass, store activations
    n_layers = len(layers)
    activations = [image] + [None] * n_layers
    with torch.no_grad():
        for layer in range(n_layers):
            if layer in linear_layer_indices:
                if layer == 32:
                    activations[layer] = activations[layer].reshape((1, 512, 7, 7))
            activation = layers[layer].forward(activations[layer])
            if isinstance(layers[layer], torch.nn.modules.pooling.AdaptiveAvgPool2d):
                activation = torch.flatten(activation, start_dim=1)
            activations[layer + 1] = activation

    # Step 3: keep only the winning class (one-hot style)
    out = activations[-1].detach()
    activations[-1] = out * (out == out.max()).float()

    # Step 4: backpropagate relevance scores
    relevances = [None] * n_layers + [activations[-1]]
    for layer in range(0, n_layers)[::-1]:
        current = layers[layer]
        # Treat max pooling layers as avg pooling
        if isinstance(current, torch.nn.MaxPool2d):
            layers[layer] = torch.nn.AvgPool2d(2)
            current = layers[layer]
        if isinstance(current, (torch.nn.Conv2d, torch.nn.AvgPool2d, torch.nn.Linear)):
            activations[layer] = activations[layer].data.requires_grad_(True)

            # Lower layers: LRP-gamma | Middle: LRP-epsilon | Upper: LRP-0
            if layer <= 16:
                rho = lambda p: p + 0.25 * p.clamp(min=0); incr = lambda z: z + 1e-9
            if 17 <= layer <= 30:
                rho = lambda p: p; incr = lambda z: z + 1e-9 + 0.25 * ((z ** 2).mean() ** .5).data
            if layer >= 31:
                rho = lambda p: p; incr = lambda z: z + 1e-9

            z = incr(new_layer(layers[layer], rho).forward(activations[layer]))
            s = (relevances[layer + 1] / z).data
            (z * s).sum().backward()
            c = activations[layer].grad
            relevances[layer] = (activations[layer] * c).data
        else:
            relevances[layer] = relevances[layer + 1]

    return relevances[0]


def lrp_map(img):
    """Returns a 2D signed relevance map (H x W), summed over colour channels."""
    rel = apply_lrp_on_vgg16(model, img)
    return rel.sum(1)[0].detach().cpu().numpy()


# %% Grad-CAM (second XAI method), implemented directly on VGG16
def grad_cam(img, class_idx=None):
    """Grad-CAM on the last conv block (14x14 feature maps). Returns (cam 0..1, class_idx, probs)."""
    feats = model.vgg16.features
    x = img.unsqueeze(0).to(device).clone().requires_grad_(True)
    a = feats[:30](x)                     # activations after the last ReLU, 512 x 14 x 14
    pooled = feats[30](a)                 # last max-pool
    pooled = model.vgg16.avgpool(pooled)
    logits = model.vgg16.classifier(torch.flatten(pooled, 1))
    probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
    if class_idx is None:
        class_idx = int(logits.argmax(1).item())
    grads = torch.autograd.grad(logits[0, class_idx], a)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
    return cam, class_idx, probs


# %% Explanation metrics (bonus)
def explanation_metrics(img, lrp, cam):
    gray = img.mean(0).numpy()
    head = gray > 0.08                                    # crude HEAD mask (skull + brain; background is black)
    pos = np.clip(lrp, 0, None)                           # positive relevance = evidence FOR the class
    lrp_in_head = pos[head].sum() / (pos.sum() + 1e-9)
    cam_in_head = cam[head].sum() / (cam.sum() + 1e-9)
    top_lrp = pos >= np.percentile(pos, 90)
    top_cam = cam >= np.percentile(cam, 90)
    iou = (top_lrp & top_cam).sum() / ((top_lrp | top_cam).sum() + 1e-9)
    lrp_top10_mass = pos[top_lrp].sum() / (pos.sum() + 1e-9)
    cam_top10_mass = cam[top_cam].sum() / (cam.sum() + 1e-9)
    return dict(lrp_relevance_in_head=lrp_in_head, gradcam_in_head=cam_in_head,
                lrp_top10pct_mass=lrp_top10_mass, gradcam_top10pct_mass=cam_top10_mass,
                lrp_gradcam_top10_IoU=iou)


# %% Produce explanation figures
def explain_and_save(idx, tag):
    img, true_label = test_dataset[idx]
    lrp = lrp_map(img)
    cam, pred, probs = grad_cam(img)

    lim = np.percentile(np.abs(lrp), 99.5) + 1e-9
    lrp_show = np.clip(lrp / lim, -1, 1)
    mri = img.permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    axes[0].imshow(mri); axes[0].set_title("MRI input")
    axes[1].imshow(lrp_show, cmap="seismic", vmin=-1, vmax=1)
    axes[1].set_title("LRP relevance\n(red = supports, blue = against)")
    axes[2].imshow(cam, cmap="jet"); axes[2].set_title("Grad-CAM heatmap")
    axes[3].imshow(mri); axes[3].imshow(cam, cmap="jet", alpha=0.45)
    axes[3].set_title("Grad-CAM overlay")
    for ax in axes:
        ax.axis("off")
    status = "CORRECT" if pred == true_label else "WRONG"
    fig.suptitle(f"True: {class_names[true_label]} | Predicted: {class_names[pred]} "
                 f"({probs[pred] * 100:.1f}% confidence) - {status}", fontsize=13, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fname = os.path.join(OUT_DIR, f"explain_{tag}_{idx}.png")
    plt.savefig(fname, dpi=200)
    plt.close()

    m = explanation_metrics(img, lrp, cam)
    m.update(dict(image_index=idx, tag=tag, true=class_names[true_label],
                  predicted=class_names[pred], confidence=float(probs[pred]), file=fname))
    print("Saved", fname)
    return m


conf = all_probs.max(1)
selected = []
# one confidently correct example per class
for c in range(len(class_names)):
    ids = np.where((all_labels == c) & (all_preds == c))[0]
    if len(ids):
        selected.append((int(ids[np.argmax(conf[ids])]), f"correct_{class_names[c]}"))
# up to 3 DISTINCT misclassified examples:
# missed tumours (predicted no_tumor) first, then most confident mistakes;
# one example per (true, predicted) pair and no duplicate images.
wrong = np.where(all_preds != all_labels)[0]
wrong = sorted(wrong, key=lambda i: (all_preds[i] != no_t, -conf[i]))
seen_pairs, seen_imgs, k = set(), [], 0
for i in wrong:
    pair = (int(all_labels[i]), int(all_preds[i]))
    img_i = test_dataset[int(i)][0]
    if pair in seen_pairs or any(torch.equal(img_i, s) for s in seen_imgs):
        continue
    seen_pairs.add(pair)
    seen_imgs.append(img_i)
    k += 1
    selected.append((int(i), f"wrong_{k}"))
    if k == 3:
        break

rows = [explain_and_save(i, tag) for i, tag in selected]
metrics_df = pd.DataFrame(rows)
metrics_df.to_csv(os.path.join(OUT_DIR, "explanation_metrics.csv"), index=False)
print(metrics_df.drop(columns=["file"]).round(3).to_string())

# %% Verification checks (saved to outputs/sanity_checks.txt)
log = []


def say(msg=""):
    print(msg)
    log.append(str(msg))


say("=== Check 1: LRP sanity - sum of input relevance vs output score of the explained class ===")
say("(LRP-gamma/epsilon absorb some relevance, so the numbers need not match exactly;")
say(" they should have the same sign and a similar size.)")
CASE_IDX = [63, 322, 318, 11, 164, 43, 101, 48, 97]
for i in CASE_IDX:
    img_i, lab_i = test_dataset[i]
    rel = apply_lrp_on_vgg16(model, img_i)
    with torch.no_grad():
        score = model(img_i.unsqueeze(0).to(device)).max().item()
    total = rel.sum().item()
    say(f"test idx {i:3d}: output score = {score:9.3f} | sum of input relevance = {total:9.3f} | ratio = {total / score:6.3f}")

say("\n=== Check 2: exact duplicate images (identical resized pixels) ===")


def pixel_hash(ds, i):
    t = ds[i][0]
    return hashlib.md5((t * 255).round().byte().numpy().tobytes()).hexdigest()


train_hash = {}
for i in range(len(train_dataset)):
    train_hash.setdefault(pixel_hash(train_dataset, i), []).append(i)
test_hash = {}
for i in range(len(test_dataset)):
    test_hash.setdefault(pixel_hash(test_dataset, i), []).append(i)

overlap = [h for h in test_hash if h in train_hash]
say(f"test images with an identical copy in the training set: {sum(len(test_hash[h]) for h in overlap)} of {len(test_dataset)}")
dup_within_test = [v for v in test_hash.values() if len(v) > 1]
say(f"groups of identical images inside the test set: {len(dup_within_test)}")
for grp in dup_within_test[:10]:
    say("  " + ", ".join(f"idx {j} ({class_names[test_dataset.samples[j][1]]})" for j in grp))
conflict = [g for g in dup_within_test if len({test_dataset.samples[j][1] for j in g}) > 1]
say(f"identical test images carrying DIFFERENT labels: {len(conflict)}")
dup_within_train = sum(1 for v in train_hash.values() if len(v) > 1)
say(f"groups of identical images inside the training set: {dup_within_train}")
say("(Near-duplicates, e.g. neighbouring slices of one patient, are NOT detected by this check.)")

say("\n=== Check 2b: leakage - test images that also occur in the training set ===")
train_labels_of_hash = {h_: {train_dataset.samples[j][1] for j in idxs} for h_, idxs in train_hash.items()}
leaked = np.zeros(len(test_dataset), dtype=bool)
conflict_train_test = []
for h_, idxs in test_hash.items():
    if h_ in train_hash:
        for j in idxs:
            leaked[j] = True
            if test_dataset.samples[j][1] not in train_labels_of_hash[h_]:
                conflict_train_test.append(j)
say(f"test images with an identical training copy: {int(leaked.sum())} / {len(leaked)} ({100 * leaked.mean():.1f}%)")
say(f"  of which the training copy carries a DIFFERENT label: {len(conflict_train_test)}")
for c, name in enumerate(class_names):
    m = all_labels == c
    say(f"  {name}: {int((leaked & m).sum())} of {int(m.sum())} test images have a training copy")
for i in CASE_IDX:
    say(f"  case idx {i:3d}: has an identical training copy = {bool(leaked[i])}")

keep = ~leaked
say(f"\n--- Evaluation on the {int(keep.sum())} test images WITHOUT an identical training copy ---")
lf_labels, lf_preds = all_labels[keep], all_preds[keep]
lf_acc = (lf_preds == lf_labels).mean()
say(f"accuracy (leak-free subset): {lf_acc:.4f}   |   accuracy (leaked subset): {(all_preds[leaked] == all_labels[leaked]).mean():.4f}   |   accuracy (all 394): {accuracy:.4f}")
lf_report = classification_report(lf_labels, lf_preds, labels=list(range(len(class_names))),
                                  target_names=class_names, digits=3, zero_division=0)
say(lf_report)
lf_cm = confusion_matrix(lf_labels, lf_preds, labels=list(range(len(class_names))))
say("confusion matrix (rows = true, columns = predicted; order " + ", ".join(class_names) + "):")
say(str(lf_cm))
lf_tumor_true = lf_labels != no_t
lf_tumor_pred = lf_preds != no_t
say(f"leak-free false negatives (tumour called no_tumor): {int((lf_tumor_true & ~lf_tumor_pred).sum())} / {int(lf_tumor_true.sum())}")
say(f"leak-free false positives (no_tumor called tumour): {int((~lf_tumor_true & lf_tumor_pred).sum())} / {int((~lf_tumor_true).sum())}")
with open(os.path.join(OUT_DIR, "leak_free_evaluation.txt"), "w") as f:
    f.write(f"Test images without an identical training copy: {int(keep.sum())} / {len(keep)}\n")
    f.write(f"Accuracy (leak-free): {lf_acc:.4f}\n\n{lf_report}\n{lf_cm}\n")

say("\n=== Check 3: file names of the case images ===")
for i in CASE_IDX:
    say(f"test idx {i:3d}: {test_dataset.samples[i][0]}")

with open(os.path.join(OUT_DIR, "sanity_checks.txt"), "w") as f:
    f.write("\n".join(log))

print("\nDone. All figures and tables are in the '" + OUT_DIR + "' folder.")