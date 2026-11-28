import os
import io
import wave
import asyncio
import discord
from discord import app_commands
from discord.ext import commands, voice_recv
from groq import Groq
from google import genai
from dotenv import load_dotenv

# .env 파일에서 API 키 불러오기
load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

groq_client = Groq(api_key=GROQ_API_KEY)
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

class TranslatorBot(commands.Bot):
    def __init__(self):
        super().__init__(command_prefix="!", intents=intents)

    async def setup_hook(self):
        # 슬래시 명령어(/join, /leave) 동기화
        await self.tree.sync()

bot = TranslatorBot()

# 음성 채널의 소리를 받아 0.8초 침묵 단위로 끊어 번역하는 클래스
class RealtimeTranslateSink(voice_recv.AudioSink):
    def __init__(self, text_channel: discord.TextChannel, loop: asyncio.AbstractEventLoop):
        super().__init__()
        self.text_channel = text_channel
        self.loop = loop
        self.user_buffers = {}
        self.user_timers = {}

    def wants_opus(self) -> bool:
        return False

    def write(self, user, data: voice_recv.VoiceData):
        if user is None or user.bot:
            return
        uid = user.id
        if uid not in self.user_buffers:
            self.user_buffers[uid] = bytearray()
        self.user_buffers[uid].extend(data.pcm)

        # 말이 멈춘 뒤 0.8초가 지나면 한 문장으로 확정하여 처리
        if uid in self.user_timers:
            self.user_timers[uid].cancel()
        self.user_timers[uid] = self.loop.call_later(
            0.8, lambda: asyncio.run_coroutine_threadsafe(self.process_audio(user), self.loop)
        )

    async def process_audio(self, user):
        pcm_data = bytes(self.user_buffers.pop(user.id, b""))
        self.user_timers.pop(user.id, None)

        # 0.5초 미만의 짧은 잡음 무시 (48kHz, 스테레오, 16bit 기준)
        if len(pcm_data) < 96000:
            return

        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(pcm_data)
        wav_io.seek(0)
        wav_io.name = "speech.wav"

        try:
            # 1단계: Groq Whisper로 음성을 텍스트로 변환
            transcription = await asyncio.to_thread(
                groq_client.audio.transcriptions.create,
                file=(wav_io.name, wav_io.read()),
                model="whisper-large-v3-turbo",
                response_format="text"
            )
            text = transcription.strip()
            if not text or len(text) < 2:
                return

            # 2단계: Gemini로 한<->일 자동 판별 및 번역
            prompt = (
                "다음 발언이 한국어면 자연스러운 일본어로, 일본어면 자연스러운 한국어로 번역해 주세요. "
                "설명이나 부가 기호 없이 오직 번역된 문장만 출력하세요.\n\n"
                f"발언: {text}"
            )
            res = await asyncio.to_thread(
                gemini_client.models.generate_content,
                model="gemini-2.5-flash",
                contents=prompt
            )
            translated = res.text.strip()

            await self.text_channel.send(f"**{user.display_name}**: {text}\n└ 🌐 {translated}")
        except Exception as e:
            print(f"오류 발생: {e}")

    def cleanup(self):
        for timer in self.user_timers.values():
            timer.cancel()
        self.user_buffers.clear()

@bot.tree.command(name="join", description="음성 채널에 입장하여 한일 실시간 번역을 시작합니다")
async def join(interaction: discord.Interaction):
    if not interaction.user.voice or not interaction.user.voice.channel:
        await interaction.response.send_message("먼저 음성 채널에 들어간 뒤 `/join`을 입력해 주세요.", ephemeral=True)
        return

    vc_channel = interaction.user.voice.channel
    if interaction.guild.voice_client:
        await interaction.guild.voice_client.move_to(vc_channel)
    else:
        vc = await vc_channel.connect(cls=voice_recv.VoiceRecvClient)
        vc.listen(RealtimeTranslateSink(interaction.channel, bot.loop))

    await interaction.response.send_message(f"🎙️ **{vc_channel.name}** 채널에 입장했습니다. 한⇔일 실시간 번역을 시작합니다.")

@bot.tree.command(name="leave", description="번역을 종료하고 음성 채널에서 퇴장합니다")
async def leave(interaction: discord.Interaction):
    if interaction.guild.voice_client:
        await interaction.guild.voice_client.disconnect()
        await interaction.response.send_message("👋 음성 채널에서 퇴장했습니다.")
    else:
        await interaction.response.send_message("Bot이 음성 채널에 없습니다.", ephemeral=True)

bot.run(DISCORD_TOKEN)