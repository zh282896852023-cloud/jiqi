# jiqi · 道路场景语义分割工作台

使用 Lyft-Udacity 的 5,000 对图像及标签，训练和测试 13 类 U-Net。支持实时训练进度、权重保存与下载、测试集指标和预测对比图。仓库历史保留原 README 的标题。

## 组员首次启动（Windows）

1. 使用已获仓库访问权限的 GitHub 账户登录，安装 Git LFS 和 64 位 Python 3.12。
2. 在 TRAE 终端执行以下命令。

   ```powershell
   git lfs install
   git clone https://github.com/zh282896852023-cloud/jiqi.git
   cd jiqi
   git lfs pull
   .\setup.ps1
   .\launch.ps1
   ```

3. 打开终端显示的网址，默认是 `http://127.0.0.1:5000`。有支持 CUDA 13.2 的 NVIDIA GPU 时，可将安装命令换成 `.\setup.ps1 -Device cu132`。

安装脚本创建本机的 `.venv`，并将 `dataset-archives/` 的 5 个数据分组还原到 `data/`。如果本机数据已齐全，脚本直接复用。数据压缩包和 `.pth` 权重使用 Git LFS 保存。原测试集划分与最佳权重随仓库提供。

## 修改项目

- 页面和交互在 `index.html` 与 `assets/`。
- 网页服务在 `app.py`，训练、验证与评估在 `runner.py`。
- 数据读取和网络结构在 `dataset.py` 与 `models/unet.py`。
- 既有最佳权重在 `checkpoints/`，网页训练生成的权重与测试结果在 `runs/`。

日常启动只需运行 `.\launch.ps1`。可用 `.\.venv\Scripts\python.exe -B -m unittest -v test_workbench` 运行单元测试。
