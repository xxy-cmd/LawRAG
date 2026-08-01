# web_ui.py
import streamlit as st
import requests
import time

st.set_page_config(page_title="LawRAG 智能法律助手", page_icon="⚖️")

st.title("⚖️ LawRAG 智能法律咨询")
st.markdown("---")

# 初始化聊天记录
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示聊天记录
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请描述您的法律问题（例如：离婚财产怎么分配？）"):
    # 展示用户消息
    st.session_state.messages.append({"role": "human", "content": prompt})
    with st.chat_message("human"):
        st.markdown(prompt)

    # 发请求到后端接口
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("🔍 正在检索法律库并分析...")
        
        try:
            response = requests.post(
                "http://localhost:8000/chat",
                json={"question": prompt,
                       "session_id": "user_123"},
                        timeout=60
            )
            
            if response.status_code == 200:
                full_response = response.json()["answer"]
                source_info = f"\n\n*(依据 {response.json()['source_count']} 条相关法条生成)*"
                
                # 模拟打字效果
                displayed_text = ""
                for char in full_response:
                    displayed_text += char
                    message_placeholder.markdown(displayed_text + "▌")
                    time.sleep(0.01)
                message_placeholder.markdown(displayed_text + source_info)
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                st.error("后端服务器返回异常，请检查后端日志。")
        except Exception as e:
            st.error(f"连接失败: {e}")

# 侧边栏
with st.sidebar:
    st.header("系统状态")
    st.success("Elasticsearch: 已连接")
    st.success("Neo4j: 已连接")
    st.info("架构：Hybrid Search + BGE Reranker")
    if st.button("清空对话"):
        st.session_state.messages = []
        st.rerun()