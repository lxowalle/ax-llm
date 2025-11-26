'''
    HTTP Tokenizer Server
    @author: neucrack@sipeed lxo@sipeed
    @update:
          - 2025-05-27: neucrack, Optimize based on https://huggingface.co/AXERA-TECH/Qwen2.5-1.5B-Instruct-CTX-Int8
          - 2025-05-30: neucrack, Add InternVL2.5 support based on https://huggingface.co/AXERA-TECH/InternVL2_5-1B
          - 2025-11-21: lxowalle, Add Qwen3-VL support based on https://huggingface.co/AXERA-TECH/Qwen3-VL-2B-Instruct-GPTQ-Int4-AX630C-P320-CTX448
    @licese: Apache-2.0
'''
from transformers import AutoTokenizer
import argparse
import uuid
from aiohttp import web
import asyncio

CHECK_CLIENT_INTERVAL = 30 # s
KEEP_ALIVE_TIMEOUT = 3600  # s

supported_models = [
    "qwen2.5",
    "qwen3",
    "deepseek-r1",
    "internvl2.5",
    "qwen3-vl"
]

model_id_map = {
    "qwen2.5": "qwen2.5_tokenizer",
    "qwen3": "qwen3_tokenizer",
    "deepseek-r1": "deepseek-r1_tokenizer",
    "internvl2.5": "internvl2_5_tokenizer",
    "qwen3-vl": "qwen3-vl_tokenizer"
}

default_system_prompt = {
    "qwen2.5": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    "qwen3": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    "deepseek-r1": "You are DeepSeek, created by DeepSeek AI. You are a helpful assistant.",
    "internvl2.5": "你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。",
    "qwen3-vl": "You are a helpful assistant."
}

# 全局字典：存储 uid 到 Tokenizer_Http 实例的映射，定时(CHECK_CLIENT_INTERVAL)检查连接状态释放资源
tokenizers = {}
connections = {}

class Tokenizer_Http():
    def __init__(self, tokenizer_type):
        self.tokenizer_type = tokenizer_type
        self.model_id = model_id_map.get(tokenizer_type, "")
        if not self.model_id:
            raise ValueError(f"Unsupported model type: {tokenizer_type}. Supported models: {supported_models}")
        # self.model_id = "deepseek-r1_tokenizer"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.messages = [
            {"role": "system", "content": default_system_prompt[tokenizer_type]},
        ]
        self.system_prompt = default_system_prompt[tokenizer_type]
        self.token_ids = []
        self.token_ids_cache = []
        if "deepseek" in self.model_id: # <｜Assistant｜>
            self.crop_tail_num = 1
        else: # Qwen2.5: <|im_start|>assistant\n
            self.crop_tail_num = 3

    def encode(self, prompt, last_reply=None):
        if last_reply is not None:
            self.messages.append({"role": "assistant", "content": last_reply})
            text = self.tokenizer.apply_chat_template(
                self.messages,
                tokenize=False,
                add_generation_prompt=True
            )
            # print("生成的文本:\n============\n", text, "============\n")
            self.token_ids = self.tokenizer.encode(text)[:-self.crop_tail_num]
        self.messages.append({"role": "user", "content": prompt})

        text = self.tokenizer.apply_chat_template(
            self.messages,
            tokenize=False,
            add_generation_prompt=True
        )
        print("Generated text:\n============\n", text, "============\n")
        token_ids = self.tokenizer.encode(text)
        # 找出新增部分
        diff = token_ids[len(self.token_ids):]
        self.token_ids = token_ids
        print("Different text:", self.decode(diff))
        return token_ids, diff

    def encode_vpm(self, prompt, num_img = 1, img_token_num = 256, video_prompt=False):
        if self.tokenizer_type == "internvl2.5":
            img_content = "<IMG_CONTEXT>" * img_token_num * num_img
            prompt = f"<img>{img_content}</img>\n{prompt}"
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            token_ids = self.tokenizer.encode(text)
            print("\tEncode VPM, token length:", len(token_ids))
        else:
            # 确定pad_token类型
            if video_prompt:
                pad_token = '<|video_pad|>'
            else:
                pad_token = '<|image_pad|>'

            # 构建视觉标记序列
            imgs_token = '<|vision_start|>' + pad_token * img_token_num * num_img + '<|vision_end|>'

            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"{imgs_token}{prompt}"}
                # 注意: 这里不包含assistant的开始标记，因为可能只需要编码到用户输入结束
            ]
            try:
                # 尝试使用chat template
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,  # 返回字符串而不是tokenized结果
                    add_generation_prompt=True  # 添加assistant的开始提示
                )
                # 使用encode进行tokenize
                token_ids = self.tokenizer.encode(text)
            except Exception as e:
                print(f"使用apply_chat_template失败，回退到原始方法: {e}")
                # 回退到原始的手动构建方法
                text = f'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{imgs_token}{prompt}<|im_end|>\n<|im_start|>assistant\n'
                token_ids = self.tokenizer.encode(text)

        return token_ids

    def decode(self, token_ids):
        self.token_ids_cache += token_ids
        text = self.tokenizer.decode(self.token_ids_cache, clean_up_tokenization_spaces = False)
        if "\ufffd" in text and len(self.token_ids_cache) < 9:
            print("text include invalid char")
            return ""
        else:
            self.token_ids_cache.clear()
            return text.replace("\ufffd","")


    @property
    def bos_id(self):
        return self.tokenizer.bos_token_id

    @property
    def eos_id(self):
        return self.tokenizer.eos_token_id

    @property
    def bos_token(self):
        return self.tokenizer.bos_token

    @property
    def eos_token(self):
        return self.tokenizer.eos_token

    @property
    def img_start_token(self):
        return self.tokenizer.encode("<|vision_start|>")[0]

    @property
    def img_context_token(self):
        return self.tokenizer.encode("<|image_pad|>")[0]

    @property
    def video_context_token(self):
        return self.tokenizer.encode("<|video_pad|>")[0]

    def reset(self, system_prompt="You are Qwen, created by Alibaba Cloud. You are a helpful assistant."):
        self.system_prompt = system_prompt
        self.messages = [
            {"role": "system", "content": system_prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            self.messages,
            tokenize=False,
            add_generation_prompt=True
        )
        token_ids = self.tokenizer.encode(text)[:-self.crop_tail_num]
        self.token_ids = token_ids
        print("\tReset token ids:", token_ids)
        print("\tRest token decode:", self.decode(token_ids))
        return token_ids

def print_request_info(request, func_type, uid = None):
    print("-- [ REQUEST {} ]{}{}".format(
        func_type,
        " uid: {}".format(uid) if uid else "",
        " {}".format(request.transport.get_extra_info('peername')) if request.transport else ""
    ))

def add_uid(tokenizer_type):
    """
    辅助函数：为每个新连接生成一个唯一的 uid，并创建 Tokenizer_Http 实例
    """
    new_uid = str(uuid.uuid4())
    tokenizers[new_uid] = Tokenizer_Http(tokenizer_type)
    return new_uid

async def handle_get_uid(request):
    print_request_info(request, "get_uid")
    # get arg tokenizer_type
    tokenizer_type = request.query.get("tokenizer_type", "")
    if tokenizer_type not in supported_models:
        print("\tUnsupported model type:", tokenizer_type)
        tokenizer_type = "qwen2.5"  # 默认使用 qwen2.5 模型
        # return web.json_response({'error': 'Unsupported model type'}, status=400)
    print("\tTokenizer type:", tokenizer_type)
    new_uid = add_uid(tokenizer_type)
    print("\tNew uid:", new_uid)
    peername = request.transport.get_extra_info('peername')
    if peername:
        connections[new_uid] = request.transport
    print(f"\tuid: {new_uid}, addr: {peername}")
    return web.json_response({'uid': new_uid})

async def handle_disconnect():
    """
    定期检查连接状态，清理断开的连接
    """
    while True:
        disconnected_uids = []
        for uid, transport in connections.items():
            # print("检查 uid:", uid, "连接关闭:", transport.is_closing(), "地址:", transport.get_extra_info('peername'))
            if transport.is_closing():  # 检测连接是否关闭
                print(f"Client uid: {uid} disconnected, addr: {transport.get_extra_info('peername')}")
                disconnected_uids.append(uid)

        # 清理断开的连接
        for uid in disconnected_uids:
            connections.pop(uid, None)
            tokenizers.pop(uid, None)

        await asyncio.sleep(CHECK_CLIENT_INTERVAL)  # 每隔 30 秒检查一次

async def on_startup(app):
    """
    在应用启动时注册清理任务
    """
    app['disconnect_task'] = asyncio.create_task(handle_disconnect())

async def on_cleanup(app):
    """
    在应用关闭时取消清理任务
    """
    disconnect_task = app.get('disconnect_task')
    if disconnect_task:
        disconnect_task.cancel()
        await disconnect_task

async def handle_bos_id(request):
    uid = request.query.get("uid")
    print_request_info(request, "bos_id", uid)
    instance: Tokenizer_Http = tokenizers.get(uid)
    if instance is None:
        return web.json_response({'error': 'Invalid uid'}, status=400)
    bos_id = instance.bos_id
    return web.json_response({'bos_id': bos_id if bos_id is not None else -1})

async def handle_eos_id(request):
    uid = request.query.get("uid")
    print_request_info(request, "eos_id", uid)
    instance: Tokenizer_Http = tokenizers.get(uid)
    if instance is None:
        return web.json_response({'error': 'Invalid uid'}, status=400)
    eos_id = instance.eos_id
    return web.json_response({'eos_id': eos_id if eos_id is not None else -1})

async def handle_encode(request):
    req = await request.json()
    uid = req.get('uid')
    print_request_info(request, "encode", uid)
    prompt = req.get('text')
    instance: Tokenizer_Http = tokenizers.get(uid)
    if instance is None:
        return web.json_response({'error': 'Invalid uid'}, status=400)
    img_prompt = req.get('img_prompt', False)
    video_prompt = req.get('video_prompt', False)
    if img_prompt:
        img_token_num = req.get("img_token_num", None)
        if img_token_num is None:
            return web.json_response({'error': 'Need img_token_num arg'}, status=400)
        token_ids = instance.encode_vpm(prompt, img_token_num=img_token_num)
        return web.json_response({'token_ids': token_ids})
    elif video_prompt:
        num_img = req.get("num_img", None)
        if num_img is None:
            return web.json_response({'error': 'Need num_img arg'}, status=400)

        img_token_num = req.get("img_token_num", None)
        if img_token_num is None:
            return web.json_response({'error': 'Need img_token_num arg'}, status=400)
        token_ids = instance.encode_vpm(prompt, img_token_num=img_token_num, num_img=num_img, video_prompt=True)
        return web.json_response({'token_ids': token_ids})
    else:
        last_reply = req.get('last_reply', None)
        token_ids, diff = instance.encode(prompt, last_reply)
        return web.json_response({'token_ids': token_ids, 'diff': diff})

async def handle_decode(request):
    req = await request.json()
    uid = req.get('uid')
    print_request_info(request, "decode", uid)
    token_ids = req.get('token_ids')
    instance: Tokenizer_Http = tokenizers.get(uid)
    if instance is None:
        return web.json_response({'error': 'Invalid uid'}, status=400)
    print("\tDecode tokens:", token_ids)
    text = instance.decode(token_ids)
    print("\tDecoded text:", text)
    return web.json_response({'text': text})

async def handle_reset(request):
    req = await request.json()
    uid = req.get("uid")
    print_request_info(request, "reset", uid)
    system_prompt = req.get("system_prompt")
    instance: Tokenizer_Http = tokenizers.get(uid)
    if instance is None:
        return web.json_response({'error': 'Invalid uid'}, status=400)
    if system_prompt is not None:
        print("\tsystem_prompt:", system_prompt)
        token_ids = instance.reset(system_prompt)
        return web.json_response({'token_ids': token_ids})
    token_ids = instance.reset()
    return web.json_response({'token_ids': token_ids})

async def handle_img_start_token(request):
    uid = request.query.get("uid")
    print_request_info(request, "img_start_token", uid)
    instance: Tokenizer_Http = tokenizers.get(uid)
    if instance is None:
        return web.json_response({'error': 'Invalid uid'}, status=400)
    img_start_token = instance.img_start_token
    return web.json_response({'img_start_token': img_start_token if img_start_token is not None else -1})

async def handle_img_context_token(request):
    uid = request.query.get("uid")
    print_request_info(request, "img_context_token", uid)
    instance: Tokenizer_Http = tokenizers.get(uid)
    if instance is None:
        return web.json_response({'error': 'Invalid uid'}, status=400)
    img_context_token = instance.img_context_token
    return web.json_response({'img_context_token': img_context_token if img_context_token is not None else -1})

async def handle_video_context_token(request):
    uid = request.query.get("uid")
    print_request_info(request, "video_context_token", uid)
    instance: Tokenizer_Http = tokenizers.get(uid)
    if instance is None:
        return web.json_response({'error': 'Invalid uid'}, status=400)
    video_context_token = instance.video_context_token
    return web.json_response({'video_context_token': video_context_token if video_context_token is not None else -1})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=12345)
    args = parser.parse_args()

    app = web.Application()
    app.router.add_route('GET', '/get_uid', handle_get_uid)
    app.router.add_route('GET', '/bos_id', handle_bos_id)
    app.router.add_route('GET', '/eos_id', handle_eos_id)
    app.router.add_route('POST', '/encode', handle_encode)
    app.router.add_route('POST', '/decode', handle_decode)
    app.router.add_route('POST', '/reset', handle_reset)
    app.router.add_route('GET', '/img_start_token', handle_img_start_token)
    app.router.add_route('GET', '/img_context_token', handle_img_context_token)
    app.router.add_route('GET', '/video_context_token', handle_video_context_token)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    web.run_app(app, host=args.host, port=args.port, keepalive_timeout=KEEP_ALIVE_TIMEOUT)

