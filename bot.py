import os
import io
import wave
import asyncio
import discord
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


def patch_opus_decoder():
    """존재하는 discord.opus.Decoder 클래스가 있을 경우 손상된 패킷 예외를 방어"""
    decoder_cls = getattr(discord.opus, "Decoder", None)
    if decoder_cls is None or not hasattr(decoder_cls, "decode"):
        return

    original_decode = decoder_cls.decode

    def safe_decode(self, data, *, fec=False):
        if not data:
            return b""
        try:
            return original_decode(self, data, fec=fec)
        except discord.opus.OpusError:
            return b""
        except Exception as e:
            print(f"Opus 디코딩 예외 무시: {e}", flush=True)
            return b""

    decoder_cls.decode = safe_decode


patch_opus_decoder()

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
        self.user_buffers: dict[int, bytearray] = {}
        self.user_timers: dict[int, asyncio.TimerHandle] = {}

    def wants_opus(self) -> bool:
        return False

    def _schedule_process(self, user: discord.abc.User):
        """메인 이벤트 루프 스레드에서 안전하게 0.8초 타이머를 재설정"""
        if self.loop.is_closed():
            return
        uid = user.id
        existing_timer = self.user_timers.pop(uid, None)
        if existing_timer is not None:
            existing_timer.cancel()

        def _trigger():
            self.user_timers.pop(uid, None)
            if not self.loop.is_closed():
                asyncio.run_coroutine_threadsafe(self.process_audio(user), self.loop)

        self.user_timers[uid] = self.loop.call_later(0.8, _trigger)

    def write(self, user, data: voice_recv.VoiceData):
        if user is None or getattr(user, "bot", False):
            return
        try:
            pcm = getattr(data, "pcm", None)
            if not pcm:
                return

            uid = user.id
            if uid not in self.user_buffers:
                self.user_buffers[uid] = bytearray()
            self.user_buffers[uid].extend(pcm)

            self.loop.call_soon_threadsafe(self._schedule_process, user)
        except Exception as e:
            print(f"오디오 쓰기 오류: {e}", flush=True)

    async def process_audio(self, user: discord.abc.User):
        pcm_data = bytes(self.user_buffers.pop(user.id, b""))
        timer = self.user_timers.pop(user.id, None)
        if timer is not None:
            timer.cancel()

        print(f"[진단] {user.display_name} PCM 바이트 수: {len(pcm_data)}", flush=True)
        # 약 0.25초 미만의 극히 짧은 잡음 무시 (48kHz, 스테레오, 16bit 기준 초당 약 192,000 bytes)
        if len(pcm_data) < 48000:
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
                response_format="text",
            )
            text = (transcription or "").strip()
            print(f"[진단] Whisper 원문: {text!r}", flush=True)
            if not text:
                return

            # 2단계: Gemini로 한<->일 자동 판별 및 번역
            prompt = (
                "다음 발언이 한국어면 자연스러운 일본어로, 일본어면 자연스러운 한국어로 번역해 주세요. "
                "설명이나 부가 기호 없이 오직 번역된 문장만 출력하세요.\n\n"
                f"발언: {text}"
            )
            res = await asyncio.to_thread(
                gemini_client.models.generate_content,
                model="gemini-3.0-flash",
                contents=prompt,
            )
            translated = (res.text or "").strip()
            print(f"[진단] Gemini 번역: {translated!r}", flush=True)
            if not translated:
                return

            await self.text_channel.send(f"**{user.display_name}**: {text}\n└ 🌐 {translated}")
            print("[진단] 채팅 전송 완료", flush=True)
        except Exception as e:
            print(f"[진단] 처리 오류: {e}", flush=True)

    def cleanup(self):
        def _clear_all():
            for timer in self.user_timers.values():
                timer.cancel()
            self.user_timers.clear()
            self.user_buffers.clear()

        if not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(_clear_all)
            except RuntimeError:
                _clear_all()
        else:
            _clear_all()


@bot.tree.command(name="join", description="음성 채널에 입장하여 한일 실시간 번역을 시작합니다")
async def join(interaction: discord.Interaction):
    if not interaction.user.voice or not interaction.user.voice.channel:
        await interaction.response.send_message(
            "먼저 음성 채널에 들어간 뒤 `/join`을 입력해 주세요.", ephemeral=True
        )
        return

    vc_channel = interaction.user.voice.channel
    sink = RealtimeTranslateSink(interaction.channel, bot.loop)

    if interaction.guild.voice_client:
        vc = interaction.guild.voice_client
        await vc.move_to(vc_channel)
        if isinstance(vc, voice_recv.VoiceRecvClient):
            try:
                vc.stop_listening()
            except Exception:
                pass
            vc.listen(sink)
    else:
        vc = await vc_channel.connect(cls=voice_recv.VoiceRecvClient)
        vc.listen(sink)import os
import io
import wave
import asyncio
import discord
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


def patch_opus_decoder():
    """존재하는 discord.opus.Decoder 클래스가 있을 경우 손상된 패킷 예외를 방어"""
    decoder_cls = getattr(discord.opus, "Decoder", None)
    if decoder_cls is None or not hasattr(decoder_cls, "decode"):
        return

    original_decode = decoder_cls.decode

    def safe_decode(self, data, *, fec=False):
        if not data:
            return b""
        try:
            return original_decode(self, data, fec=fec)
        except discord.opus.OpusError:
            return b""
        except Exception as e:
            print(f"Opus 디코딩 예외 무시: {e}", flush=True)
            return b""

    decoder_cls.decode = safe_decode


patch_opus_decoder()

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
        self.user_buffers: dict[int, bytearray] = {}
        self.user_timers: dict[int, asyncio.TimerHandle] = {}

    def wants_opus(self) -> bool:
        return False

    def _schedule_process(self, user: discord.abc.User):
        """메인 이벤트 루프 스레드에서 안전하게 0.8초 타이머를 재설정"""
        if self.loop.is_closed():
            return
        uid = user.id
        existing_timer = self.user_timers.pop(uid, None)
        if existing_timer is not None:
            existing_timer.cancel()

        def _trigger():
            self.user_timers.pop(uid, None)
            if not self.loop.is_closed():
                asyncio.run_coroutine_threadsafe(self.process_audio(user), self.loop)

        self.user_timers[uid] = self.loop.call_later(0.8, _trigger)

    def write(self, user, data: voice_recv.VoiceData):
        if user is None or getattr(user, "bot", False):
            return
        try:
            pcm = getattr(data, "pcm", None)
            if not pcm:
                return

            uid = user.id
            if uid not in self.user_buffers:
                self.user_buffers[uid] = bytearray()
            self.user_buffers[uid].extend(pcm)

            self.loop.call_soon_threadsafe(self._schedule_process, user)
        except Exception as e:
            print(f"오디오 쓰기 오류: {e}", flush=True)

    async def process_audio(self, user: discord.abc.User):
        pcm_data = bytes(self.user_buffers.pop(user.id, b""))
        timer = self.user_timers.pop(user.id, None)
        if timer is not None:
            timer.cancel()

        print(f"[진단] {user.display_name} PCM 바이트 수: {len(pcm_data)}", flush=True)
        # 약 0.25초 미만의 극히 짧은 잡음 무시 (48kHz, 스테레오, 16bit 기준 초당 약 192,000 bytes)
        if len(pcm_data) < 48000:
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
                response_format="text",
            )
            text = (transcription or "").strip()
            print(f"[진단] Whisper 원문: {text!r}", flush=True)
            if not text:
                return

            # 2단계: Gemini로 한<->일 자동 판별 및 번역
            prompt = (
                "다음 발언이 한국어면 자연스러운 일본어로, 일본어면 자연스러운 한국어로 번역해 주세요. "
                "설명이나 부가 기호 없이 오직 번역된 문장만 출력하세요.\n\n"
                f"발언: {text}"
            )
            res = await asyncio.to_thread(
                gemini_client.models.generate_content,
                model="gemini-3.0-flash",
                contents=prompt,
            )
            translated = (res.text or "").strip()
            print(f"[진단] Gemini 번역: {translated!r}", flush=True)
            if not translated:
                return

            await self.text_channel.send(f"**{user.display_name}**: {text}\n└ 🌐 {translated}")
            print("[진단] 채팅 전송 완료", flush=True)
        except Exception as e:
            print(f"[진단] 처리 오류: {e}", flush=True)

    def cleanup(self):
        def _clear_all():
            for timer in self.user_timers.values():
                timer.cancel()
            self.user_timers.clear()
            self.user_buffers.clear()

        if not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(_clear_all)
            except RuntimeError:
                _clear_all()
        else:
            _clear_all()


@bot.tree.command(name="join", description="음성 채널에 입장하여 한일 실시간 번역을 시작합니다")
async def join(interaction: discord.Interaction):
    if not interaction.user.voice or not interaction.user.voice.channel:
        await interaction.response.send_message(
            "먼저 음성 채널에 들어간 뒤 `/join`을 입력해 주세요.", ephemeral=True
        )
        return

    await interaction.response.defer(thinking=True)
    vc_channel = interaction.user.voice.channel
    sink = RealtimeTranslateSink(interaction.channel, bot.loop)

    last_err = None
    for attempt in range(1, 3):
        try:
            if interaction.guild.voice_client:
                try:
                    await interaction.guild.voice_client.disconnect(force=True)
                except Exception:
                    pass
                await asyncio.sleep(1.5)

            connected_vc = await vc_channel.connect(
                cls=voice_recv.VoiceRecvClient, timeout=25.0, reconnect=True
            )
            connected_vc.listen(sink)
            await interaction.followup.send(
                f"🎙️ **{vc_channel.name}** 채널에 입장했습니다. 한⇔일 실시간 번역을 시작합니다."
            )
            return
        except Exception as e:
            last_err = e
            print(f"[진단] 음성 연결 시도 {attempt} 실패: {e}", flush=True)
            await asyncio.sleep(1.5)

    try:
        if interaction.guild.voice_client:
            await interaction.guild.voice_client.disconnect(force=True)
    except Exception:
        pass
    await interaction.followup.send(
        f"⚠️ 음성 채널 연결이 시간 초과되었습니다(`{type(last_err).__name__}`). 잠시 후 `/join`을 다시 시도해 주세요."
    )


@bot.tree.command(name="leave", description="번역을 종료하고 음성 채널에서 퇴장합니다")
async def leave(interaction: discord.Interaction):
    if interaction.guild.voice_client:
        vc = interaction.guild.voice_client
        if isinstance(vc, voice_recv.VoiceRecvClient):
            try:
                vc.stop_listening()
            except Exception:
                pass
        await vc.disconnect()
        await interaction.response.send_message("👋 음성 채널에서 퇴장했습니다.")
    else:
        await interaction.response.send_message("Bot이 음성 채널에 없습니다.", ephemeral=True)


if not DISCORD_TOKEN:
    raise RuntimeError("DISCORD_TOKEN 환경 변수가 설정되어 있지 않습니다.")

bot.run(DISCORD_TOKEN)

    await interaction.response.send_message(
        f"🎙️ **{vc_channel.name}** 채널에 입장했습니다. 한⇔일 실시간 번역을 시작합니다."
    )


@bot.tree.command(name="leave", description="번역을 종료하고 음성 채널에서 퇴장합니다")
async def leave(interaction: discord.Interaction):
    if interaction.guild.voice_client:
        vc = interaction.guild.voice_client
        if isinstance(vc, voice_recv.VoiceRecvClient):
            try:
                vc.stop_listening()
            except Exception:
                pass
        await vc.disconnect()
        await interaction.response.send_message("👋 음성 채널에서 퇴장했습니다.")
    else:
        await interaction.response.send_message("Bot이 음성 채널에 없습니다.", ephemeral=True)


if not DISCORD_TOKEN:
    raise RuntimeError("DISCORD_TOKEN 환경 변수가 설정되어 있지 않습니다.")

bot.run(DISCORD_TOKEN)