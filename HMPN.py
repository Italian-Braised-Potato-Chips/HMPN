# -*- coding: utf-8 -*-
import numpy as np
import os
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.special import ive as scipy_ive
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score
import random
import copy
import re

# ===================== 全局配置 =====================
# ===================== Global Configuration =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)
torch.backends.cudnn.benchmark = True

# 数据参数
# Data Parameters
TIME_WINDOW = 4000
TOTAL_CLASSES = 6
REAL_DATA_ROOT = r"D:/DATA/IGBT_data/data1"


# 域增量学习任务配置
# Domain-incremental Learning Task Configuration
TASK_POWER_RANGES = {
    1:(0.2,0.4),
    2:(0.4,0.6),
    3:(0.6,0.8),
    4:(0.8,1)
}

NUM_TASKS = len(TASK_POWER_RANGES)

# 训练参数
# Training Parameters
BATCH_SIZE = 64
TASK_EPOCHS = 50
LEARNING_RATE = 0.001
KL_WEIGHT = 0.2
CLS_WEIGHT = 1.0
ALPHA = 0.7

# 模型参数
# Model Parameters
HIDDEN_DIM = 64
VMF_DIM = 64


# ===================== float64 Bessel计算：不使用渐近近似 =====================
# ===================== Float64 Bessel Computation Without Asymptotic Approximation =====================
class LogBesselIFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nu, x):
        """
        计算 log(I_nu(x))：
            log(I_nu(x)) = log(ive(nu, x)) + x
        """
        x_safe = torch.clamp(x, min=1e-6)
        x_np = x_safe.detach().double().cpu().numpy()

        ive_np = scipy_ive(float(nu), x_np)
        ive_np = np.where(np.abs(ive_np) < 1e-300, 1e-300, ive_np)

        logI_np = np.log(ive_np) + x_np
        logI_np = np.nan_to_num(logI_np, nan=-700.0, posinf=700.0, neginf=-700.0)

        ctx.nu = float(nu)
        ctx.save_for_backward(x_safe)

        return torch.tensor(logI_np, dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, grad_output):
        """
        d/dx log(I_nu(x)) = I_{nu+1}(x)/I_nu(x) + nu/x
        """
        x_safe, = ctx.saved_tensors
        nu = ctx.nu
        x_np = x_safe.detach().double().cpu().numpy()

        ive_nu = scipy_ive(nu, x_np)
        ive_nu1 = scipy_ive(nu + 1.0, x_np)

        ive_nu = np.where(np.abs(ive_nu) < 1e-300, 1e-300, ive_nu)
        ratio_np = ive_nu1 / ive_nu
        ratio_np = np.nan_to_num(ratio_np, nan=1e-12, posinf=1.0 - 1e-8, neginf=1e-12)
        ratio_np = np.clip(ratio_np, 1e-12, 1.0 - 1e-8)

        grad_np = ratio_np + nu / np.maximum(x_np, 1e-6)
        grad_np = np.nan_to_num(grad_np, nan=0.0, posinf=1e3, neginf=-1e3)
        grad_np = np.clip(grad_np, -1e3, 1e3)

        grad_tensor = torch.tensor(grad_np, dtype=x_safe.dtype, device=x_safe.device)
        return None, grad_output * grad_tensor


class BesselRatioFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nu, x):
        """
        计算 ratio = I_{nu+1}(x) / I_nu(x)
        使用 ive 比值，避免 exp 溢出/下溢
        """
        x_safe = torch.clamp(x, min=1e-6)
        x_np = x_safe.detach().double().cpu().numpy()

        ive_nu = scipy_ive(float(nu), x_np)
        ive_nu1 = scipy_ive(float(nu) + 1.0, x_np)

        ive_nu = np.where(np.abs(ive_nu) < 1e-300, 1e-300, ive_nu)
        ratio_np = ive_nu1 / ive_nu
        ratio_np = np.nan_to_num(ratio_np, nan=1e-12, posinf=1.0 - 1e-8, neginf=1e-12)
        ratio_np = np.clip(ratio_np, 1e-12, 1.0 - 1e-8)

        ratio_tensor = torch.tensor(ratio_np, dtype=x.dtype, device=x.device)

        ctx.nu = float(nu)
        ctx.save_for_backward(x_safe, ratio_tensor)
        return ratio_tensor

    @staticmethod
    def backward(ctx, grad_output):
        """
        dr/dx = 1 - r^2 - ((2nu + 1)/x) * r
        """
        x_safe, ratio = ctx.saved_tensors
        nu = ctx.nu

        grad = 1.0 - ratio * ratio - ((2.0 * nu + 1.0) / torch.clamp(x_safe, min=1e-6)) * ratio
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        grad = torch.clamp(grad, min=-1e3, max=1e3)

        return None, grad_output * grad


# ===================== vMF KL 散度计算（完整反传版） =====================
# ===================== vMF KL Divergence With Full Backpropagation =====================
def vmf_kl_divergence(mu_q, kappa_q, mu_p, kappa_p):
    """Compute the mean KL divergence between two vMF distributions."""
    if mu_q.dim() == 1:
        mu_q = mu_q.unsqueeze(0)
    if mu_p.dim() == 1:
        mu_p = mu_p.unsqueeze(0)

    batch_size, dimension = mu_q.shape
    device = mu_q.device
    dtype = mu_q.dtype

    kappa_q = torch.as_tensor(
        kappa_q, dtype=dtype, device=device
    ).reshape(-1)
    kappa_p = torch.as_tensor(
        kappa_p, dtype=dtype, device=device
    ).reshape(-1)

    if kappa_q.numel() == 1:
        kappa_q = kappa_q.expand(batch_size)
    if kappa_p.numel() == 1:
        kappa_p = kappa_p.expand(batch_size)
    if mu_p.shape[0] == 1:
        mu_p = mu_p.expand_as(mu_q)

    kappa_q = torch.clamp(kappa_q, min=1e-6)
    kappa_p = torch.clamp(kappa_p, min=1e-6)

    nu = dimension / 2.0 - 1.0

    log_i_q = LogBesselIFunction.apply(nu, kappa_q)
    log_i_p = LogBesselIFunction.apply(nu, kappa_p)
    ratio_q = BesselRatioFunction.apply(nu, kappa_q)

    cosine = torch.sum(mu_q * mu_p, dim=-1)
    cosine = torch.clamp(cosine, min=-1.0, max=1.0)

    log_normalizer_ratio = (
        nu * (
            torch.log(kappa_q + 1e-8)
            - torch.log(kappa_p + 1e-8)
        )
        - log_i_q
        + log_i_p
    )
    directional_term = ratio_q * (
        kappa_q - kappa_p * cosine
    )

    kl = log_normalizer_ratio + directional_term
    kl = torch.nan_to_num(
        kl,
        nan=0.0,
        posinf=1e3,
        neginf=0.0,
    )

    return torch.clamp(kl, min=0.0).mean()


# ===================== 提取模型的全局vMF参数 =====================
# ===================== Extraction of Global vMF Parameters =====================
def get_model_global_vmf_params(model, data_loader, device):
    model.eval()
    all_mu = []
    all_kappa = []

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            _, mu, kappa = model(x)
            all_mu.append(mu.cpu())
            all_kappa.append(kappa.cpu())

    global_mu = torch.cat(all_mu, dim=0).mean(dim=0).to(device)
    global_mu = F.normalize(global_mu, p=2, dim=-1)
    global_kappa = torch.cat(all_kappa, dim=0).mean().to(device)
    global_kappa = torch.clamp(global_kappa, min=0.1)

    return global_mu, global_kappa


# ===================== 物理小波卷积核 =====================
# ===================== Physical Wavelet Convolution Kernel =====================
class WaveletConvOperator(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=63):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        
        self.s = nn.Parameter(torch.ones(out_channels, in_channels, 1) * 0.5)
        self.u = nn.Parameter(torch.zeros(out_channels, in_channels, 1))

        
        self.gamma = nn.Parameter(torch.tensor(0.5))

        t = torch.linspace(-1, 1, kernel_size)
        self.register_buffer("t", t)

    def forward(self, x):
        t = self.t.to(x.device)

        
        s = torch.abs(self.s) + 1e-4
        u = self.u

        tau = (t - u) / s

        mexhat = (1 - tau**2) * torch.exp(-(tau**2) / 2)
        mexhat = mexhat / torch.sqrt(s)

      
        morlet = torch.exp(-(tau**2) / 2) * torch.cos(5 * tau)
        morlet = morlet / torch.sqrt(s)

     
        gamma = torch.sigmoid(self.gamma)
        weight = gamma * mexhat + (1 - gamma) * morlet

        weight = weight / (torch.norm(weight, dim=-1, keepdim=True) + 1e-6)

        return F.conv1d(x, weight, padding=self.kernel_size // 2)

# ===================== Wavelet-ConvGRU 单元 =====================
# ===================== Wavelet-ConvGRU Cell =====================
class WaveletConvGRUCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=63):
        super().__init__()
        self.wave_x = WaveletConvOperator(in_channels, hidden_channels * 3, kernel_size)
        self.conv_h = nn.Conv1d(hidden_channels, hidden_channels * 3, kernel_size=1)

    def forward(self, x, h_prev):
        x_gates = self.wave_x(x)
        h_gates = self.conv_h(h_prev)

        x_z, x_r, x_h = x_gates.chunk(3, dim=1)
        h_z, h_r, h_h = h_gates.chunk(3, dim=1)

        z = torch.sigmoid(x_z + h_z)
        r = torch.sigmoid(x_r + h_r)
        h_tilde = torch.tanh(x_h + r * h_h)

        return (1 - z) * h_prev + z * h_tilde


# ===================== 主网络 =====================
# ===================== Main Network =====================
class PhysicalConvGRUNet(nn.Module):
    def __init__(self, input_channels, num_classes, hidden_channels=64, vmf_dim=64):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.vmf_dim = vmf_dim
        self.num_classes = num_classes
        self.cell = WaveletConvGRUCell(input_channels, hidden_channels)

        self.feature_extractor = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_channels, 128),
            nn.ReLU(),
            nn.Linear(128, self.vmf_dim),
            nn.ReLU()
        )

        self.cls_head = nn.Sequential(
            nn.Linear(self.vmf_dim, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_classes)
        )

        self.mu_head = nn.Linear(self.vmf_dim, self.vmf_dim)
        self.kappa_head = nn.Linear(self.vmf_dim, 1)

        self.KAPPA_MIN = 0.1

    def forward(self, x):
        x = x.transpose(1, 2)
        B, C, L = x.shape

        num_segments = 10
        seg_len = L // num_segments
        h = torch.zeros(B, self.hidden_channels, seg_len, device=x.device)

        for i in range(num_segments):
            x_seg = x[:, :, i * seg_len:(i + 1) * seg_len]
            h = self.cell(x_seg, h)

        features = self.feature_extractor(h)
        cls_logits = self.cls_head(features)

        mu = self.mu_head(features)
        mu = F.normalize(mu, p=2, dim=-1)

        raw_kappa = self.kappa_head(features).squeeze(1)
        kappa = self.KAPPA_MIN + F.softplus(raw_kappa)

        return cls_logits, mu, kappa

    def get_vmf_params(self, x):
        cls_logits, mu, kappa = self.forward(x)
        return mu, kappa


# ===================== 数据处理（按任务划分功率区间） =====================
# ===================== Data Processing by Task Power Ranges =====================
def load_task_data_by_power_range(root_dir, task_power_ranges):

    folder_list = sorted([f for f in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, f))])
    selected_folders = folder_list[:TOTAL_CLASSES]
    folder_to_label = {folder: idx for idx, folder in enumerate(selected_folders)}

    task_files = {task_id: [] for task_id in task_power_ranges.keys()}

    for folder_name in selected_folders:
        folder_path = os.path.join(root_dir, folder_name)
        label = folder_to_label[folder_name]
        mat_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.mat')])

        file_info_list = []
        for mat_file in mat_files:
            match = re.search(r'-?(\d+)V-(\d+)\.mat$', mat_file)
            if not match:
                continue
            try:
                voltage = int(match.group(1))
                resistance = int(match.group(2))
                if resistance == 0:
                    continue
                power = (voltage ** 2) / float(resistance)
                file_info_list.append((power, mat_file, folder_path, label))
            except Exception:
                continue

        if len(file_info_list) < 20:
            continue

        sorted_file_info = sorted(file_info_list, key=lambda x: x[0])
        total_valid_files = len(sorted_file_info)

        for task_id, (start_ratio, end_ratio) in task_power_ranges.items():
            start_idx = int(total_valid_files * start_ratio)
            end_idx = int(total_valid_files * end_ratio)
            task_files[task_id].extend(sorted_file_info[start_idx:end_idx])

    def load_and_split_files(file_list, test_size=0.2):
        data, labels = [], []
        for power, mat_file, folder_path, label in file_list:
            try:
                mat_path = os.path.join(folder_path, mat_file)
                mat_data = sio.loadmat(mat_path)
                signals = mat_data['newData'][0, 0]['signals'][0, 0]['values']
                if signals.ndim == 3:
                    signals = signals.squeeze()
                if signals.shape[0] == 3 and signals.shape[1] > 3:
                    signals = signals.T
                elif signals.ndim != 2 or signals.shape[1] != 3:
                    continue
                signals = signals.astype(np.float32)
                data.append(signals)
                labels.append(label)
            except Exception:
                continue

        train_data, test_data, train_label, test_label = train_test_split(
            data, labels, test_size=test_size, random_state=SEED, shuffle=True
        )
        return (train_data, train_label), (test_data, test_label)

    task_data = {}
    task1_train_raw, _ = load_and_split_files(task_files[1])
    all_task1_train = np.vstack([feat for feat in task1_train_raw[0]])
    scaler = MinMaxScaler()
    scaler.fit(all_task1_train)

    def normalize_data(data_tuple, scaler):
        data, labels = data_tuple
        normalized_data = [scaler.transform(feat) for feat in data]
        return normalized_data, labels

    for task_id in task_power_ranges.keys():
        train_raw, test_raw = load_and_split_files(task_files[task_id])
        train_norm = normalize_data(train_raw, scaler)
        test_norm = normalize_data(test_raw, scaler)
        task_data[task_id] = (train_norm, test_norm)

    return task_data, folder_to_label, scaler


# For ease of code application, sliding-window sampling has been removed and replaced with direct input.
# 为了便于代码应用，已将滑窗采样代码去除并改为直接输入。
def create_direct_input_samples(all_signals, all_labels, input_length):
    X, y = [], []

    for signal, label in zip(all_signals, all_labels):
        signal = np.asarray(signal, dtype=np.float32)

        if signal.ndim != 2 or signal.shape[1] != 3:
            continue

        if signal.shape[0] < input_length:
            continue

        X.append(signal[:input_length])
        y.append(label)

    if not X:
        raise ValueError(
            "No valid input samples were generated. "
            f"Each signal must contain at least {input_length} data points."
        )

    return (
        np.stack(X).astype(np.float32),
        np.asarray(y, dtype=np.int64),
    )


# ===================== 单任务训练函数 =====================
# ===================== Single-Task Training Function =====================
@torch.no_grad()
def evaluate_accuracy(model, data_loader, device):
    """Evaluate a fixed model on one complete data loader."""
    model.eval()
    predictions = []
    targets = []

    for inputs, labels in data_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        logits, _, _ = model(inputs)
        predictions.extend(
            torch.argmax(logits, dim=1).cpu().numpy()
        )
        targets.extend(labels.cpu().numpy())

    return accuracy_score(targets, predictions)


def train_single_task(
    task_id,
    model,
    prev_model,
    train_loader,
    test_loader,
    prev_vmf_mu,
    prev_vmf_kappa,
    epochs,
    device,
):
    """Train one task and retain the final-epoch model."""
    if prev_model is not None:
        with torch.no_grad():
            for parameter, previous_parameter in zip(
                model.parameters(),
                prev_model.parameters(),
            ):
                parameter.copy_(
                    ALPHA * previous_parameter
                    + (1.0 - ALPHA) * parameter
                )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    classification_loss = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits, mu_q, kappa_q = model(inputs)
            cls_loss = classification_loss(logits, labels)

            if task_id == 1:
                mu_p = F.normalize(
                    torch.ones(VMF_DIM, device=device),
                    p=2,
                    dim=-1,
                )
                kappa_p = 1.0
            else:
                if prev_vmf_mu is None or prev_vmf_kappa is None:
                    raise RuntimeError(
                        "Previous vMF parameters are required "
                        "after the first task."
                    )
                mu_p = prev_vmf_mu
                kappa_p = prev_vmf_kappa

            kl_loss = vmf_kl_divergence(
                mu_q,
                kappa_q,
                mu_p,
                kappa_p,
            )

            loss = (
                CLS_WEIGHT * cls_loss
                + KL_WEIGHT * kl_loss
            )
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )
            optimizer.step()

        train_acc = evaluate_accuracy(
            model,
            train_loader,
            device,
        )
        test_acc = evaluate_accuracy(
            model,
            test_loader,
            device,
        )

        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Test Acc: {test_acc:.4f}"
        )

    current_vmf_mu, current_vmf_kappa = (
        get_model_global_vmf_params(
            model,
            train_loader,
            device,
        )
    )

    return model, current_vmf_mu, current_vmf_kappa


# ===================== 终身学习评估 =====================
# ===================== Lifelong Learning Evaluation =====================
def evaluate_lifelong_learning(
    task_models,
    task_test_loaders,
    device,
):
    """Print the domain-incremental learning accuracy matrix."""
    results = {}

    for stage_id in sorted(task_models):
        model = task_models[stage_id].to(device)
        model.eval()

        results[stage_id] = {
            task_id: evaluate_accuracy(
                model,
                task_test_loaders[task_id],
                device,
            )
            for task_id in sorted(task_test_loaders)
        }

        task_models[stage_id] = model.cpu()

    task_ids = sorted(task_test_loaders)

    print("\n=== Domain-incremental Learning Accuracy Matrix ===")
    print(
        "Stage/Test"
        + "".join(
            f"\tTask {task_id}"
            for task_id in task_ids
        )
    )

    for stage_id in sorted(results):
        print(
            f"Stage {stage_id}"
            + "".join(
                f"\t{results[stage_id][task_id]:.4f}"
                for task_id in task_ids
            )
        )

    return results


# ===================== 主函数 =====================
# ===================== Main Function =====================
def main():
    task_data, _, _ = load_task_data_by_power_range(
        REAL_DATA_ROOT,
        TASK_POWER_RANGES,
    )

    task_loaders = {}
    task_test_loaders = {}

    for task_id in sorted(TASK_POWER_RANGES):
        train_raw, test_raw = task_data[task_id]

        train_x, train_y = create_direct_input_samples(
            train_raw[0],
            train_raw[1],
            TIME_WINDOW,
        )
        test_x, test_y = create_direct_input_samples(
            test_raw[0],
            test_raw[1],
            TIME_WINDOW,
        )

        train_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(train_x),
                torch.from_numpy(train_y),
            ),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        test_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(test_x),
                torch.from_numpy(test_y),
            ),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        task_loaders[task_id] = (
            train_loader,
            test_loader,
        )
        task_test_loaders[task_id] = test_loader

    task_models = {}
    prev_model = None
    prev_vmf_mu = None
    prev_vmf_kappa = None

    for task_id in sorted(TASK_POWER_RANGES):
        print("\n" + "=" * 72)
        print(
            f"Task Stage {task_id}/{NUM_TASKS} "
            f"| Power Range: {TASK_POWER_RANGES[task_id]}"
        )
        print("=" * 72)

        model = PhysicalConvGRUNet(
            input_channels=3,
            num_classes=TOTAL_CLASSES,
            hidden_channels=HIDDEN_DIM,
            vmf_dim=VMF_DIM,
        ).to(DEVICE)

        train_loader, test_loader = task_loaders[task_id]

        model, current_vmf_mu, current_vmf_kappa = (
            train_single_task(
                task_id=task_id,
                model=model,
                prev_model=prev_model,
                train_loader=train_loader,
                test_loader=test_loader,
                prev_vmf_mu=prev_vmf_mu,
                prev_vmf_kappa=prev_vmf_kappa,
                epochs=TASK_EPOCHS,
                device=DEVICE,
            )
        )

        task_models[task_id] = copy.deepcopy(model).cpu()

        print(f"Task Stage {task_id} completed.")

        prev_model = model
        prev_vmf_mu = current_vmf_mu
        prev_vmf_kappa = current_vmf_kappa

    evaluate_lifelong_learning(
        task_models,
        task_test_loaders,
        DEVICE,
    )


if __name__ == "__main__":
    main()
    input("\nPress Enter to exit...（按回车键退出）")