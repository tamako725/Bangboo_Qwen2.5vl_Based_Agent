# 问题总结（交付开发使用）
## 一、现象汇总
1. 本地Windows客户端连接云机FastAPI WebSocket，报错：`did not receive a valid HTTP response`、握手中途连接被关闭；
2. 本地HTML测试WebSocket，浏览器提示`Connection closed before receiving a handshake response`；
3. 浏览器访问云机健康接口 `http://116.172.94.26:6008/health` 返回 `ERR_EMPTY_RESPONSE`，服务器未返回任何数据直接断连；
4. 前置验证：`Test-NetConnection 公网IP -Port 6008` TCP端口连通，云机uvicorn控制台显示服务启动、模型加载日志完整，看似正常监听0.0.0.0:6008。

## 二、根因定位
FastAPI/uvicorn 为异步事件循环架构，**全局作用域同步重型模型加载代码阻塞主线程**：
```python
# 阻塞代码，卡死uvicorn事件循环，无法处理任何HTTP/WS请求
eui_engine = EUIEngine()
initialize("Qwen2.5-VL-7B-Instruct")
```
模型加载属于同步耗时操作，写在全局会抢占uvicorn唯一主线程，所有外部请求到达后服务无线程处理，直接断开连接，出现空响应、WebSocket握手失败。

## 三、修复方案
1. **核心改造：将同步模型初始化移入异步startup钩子**
   - 全局仅声明空变量，不在全局加载模型；
   - 使用`@app.on_event("startup")`异步函数后台加载VL模型、EUI引擎，不阻塞uvicorn监听；
2. **健康接口增强**
   `/health` 增加状态判断：模型未加载完成返回`loading`，加载完毕返回`ok`，方便外部判断服务就绪状态；
3. **uvicorn启动优化**
   增加`log_level="debug"`输出完整请求/握手日志，便于后续排错；
4. **临时验证手段**
   注释全局模型加载代码，重启后若`/health`正常返回，可佐证阻塞根因；
5. **配套环境校验项（Autodl容器）**
   - 容器端口映射必须配置`6008:6008`；
   - 容器内端口监听需为`0.0.0.0:6008`，禁止仅监听127.0.0.1；
   - 提前用`nvidia-smi`确认显存充足，避免模型加载OOM卡死进程。

## 四、配套客户端兼容补充（可选优化）
1. Windows本地升级`websockets`库至最新版本；
2. 废弃库自带`send_json/recv_json`，手动序列化、解析JSON字符串收发，规避旧版本握手兼容bug；
3. 本地运行时关闭VPN/代理，防止握手HTTP头被篡改导致服务断连。