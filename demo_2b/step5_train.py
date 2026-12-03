"""Step 5: fine-tune。
用法: OPENCV_IO_ENABLE_OPENEXR=1 python step5_train.py D0|D1
从预训练模型(state_dict 转存版) fine-tune, 配置与 YOPO-Rally train_network.py 一致
(MSELoss, AdamW lr=1e-3, AMP, batch 64, epochs 20, 90/10 划分, seed=0)。
输出: models/{group}/yopo_net.pth (TorchScript) + yopo_net_state.pth
"""
import os
import sys

import torch

from diablo_python.network import creata_yopo_trainer

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    group = sys.argv[1]
    assert os.path.isdir(os.path.join(DEMO_DIR, "data/" + group))
    data_folder = os.path.join(DEMO_DIR, f"data/{group}")
    model_folder = os.path.join(DEMO_DIR, f"models/{group}")
    log_folder = os.path.join(DEMO_DIR, f"logs/{group}")
    os.makedirs(model_folder, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = creata_yopo_trainer(
        batch_size=64,
        data_folder_path=data_folder,
        device=device,
        epochs=20,
        model_folder=model_folder,
        log_folder=log_folder,
        save_on_exit=True,
        random_seed=0,
    )
    trainer.train(
        checkpoint_path=os.path.join(DEMO_DIR, "models/pretrained_state.pth")
    )
    trainer.save_model()


if __name__ == "__main__":
    main()
