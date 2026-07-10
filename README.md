# Bangboo_Qwen2.5vl_Based_Agent
## Server 配置
使用RTX5090机器配置服务端

系统依赖直接使用Autodl镜像https://www.autodl.art/i/QwenLM/Qwen2.5-VL/Qwen2.5-VL-ALL/2383/1

之后进入数据盘autodl-tmp克隆项目代码
```
git clone https://github.com/tamako725/Bangboo_Qwen2.5vl_Based_Agent.git
```

拖拽Qwen2.5-VL-7B模型至model目录,文件结构如下:
```
Bangboo_Qwen2.5vl_Based_Agent
├─ server
├─ client
├─ model
│   └─ Qwen
│        └─ Qwen2.5-VL-7B-Instruct
└─ .gitignore
```
运行服务端代码
```
cd server
python bomb_server.py
```
## Client 配置
在Windows上配置客户端，根据audodl云机映射的公网地址，修改client.py中的server_ip为公网地址
```
cd client
python bomb_client.py
```
之后打开网页http://127.0.0.1:7861/即可访问客户端

## 触发教程
打开录像开启图像接收，打开录制开启语音接收，客户端会打印本次Qwen2.5-VL-7B模型的推理结果,按Ctrl+C停止
