"""
main.py - Консольный скрипт для анализа Telegram-каналов с использованием Hydrogram и Gemini API.
Добавлен пакетный анализ (батчинг по 5 каналов) для обхода лимитов и резервный одиночный fallback.
"""

import os
import sys
import asyncio
import json
import re
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Загрузка переменных окружения
load_dotenv()

# Проверка наличия необходимых библиотек
try:
    from hydrogram import Client
    from hydrogram.raw import functions, types
    from hydrogram.errors import FloodWait, RPCError
except ImportError:
    print("❌ Ошибка: Библиотека 'hydrogram' не установлена.")
    print("Пожалуйста, убедитесь, что вы используете виртуальное окружение и установили зависимости: pip install -r requirements.txt")
    sys.exit(1)

try:
    from google import genai
    from google.genai import types as genai_types
    from google.genai import errors
except ImportError:
    print("❌ Ошибка: Библиотека 'google-genai' не установлена.")
    print("Пожалуйста, убедитесь, что вы используете виртуальное окружение и установили зависимости: pip install -r requirements.txt")
    sys.exit(1)

# Чтение и валидация конфигурации
API_ID = os.getenv("API_ID")
API_HASH = os.getenv("API_HASH")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Проверка на плейсхолдеры
is_configured = True
if not API_ID or not API_HASH or not GEMINI_API_KEY:
    is_configured = False
elif "твой_" in str(API_ID) or "твой_" in str(API_HASH) or "твой_" in str(GEMINI_API_KEY):
    is_configured = False

if not is_configured:
    print("❌ Ошибка конфигурации в файле .env!")
    print("Пожалуйста, отредактируйте файл .env и укажите реальные API_ID, API_HASH и GEMINI_API_KEY.")
    sys.exit(1)

try:
    API_ID = int(API_ID)
except ValueError:
    print("❌ Ошибка: API_ID в .env должен быть числом.")
    sys.exit(1)

GEMINI_DELAY = int(os.getenv("GEMINI_DELAY", 5))
TELEGRAM_JOIN_DELAY = int(os.getenv("TELEGRAM_JOIN_DELAY", 15))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
AUTO_JOIN = os.getenv("AUTO_JOIN", "True").lower() == "true"

# Pydantic схема ответа для Gemini Structured Output (одиночный канал)
class ChannelAnalysis(BaseModel):
    channel: str = Field(description="Юзернейм или ID канала (например, @username)")
    category: str = Field(description="Конкретное направление контента (например: Ретродропы, Python-разработка, Трейдинг, Общие новости)")
    broad_topic: str = Field(description="Один из основных разделов для группировки: 'Тестнеты', 'Промоакции бирж', 'Программирование' или 'Другое'")
    quality_score: int = Field(description="Оценка качества контента от 1 до 10 (где 10 — уникальная альфа/авторский контент, а 1 — сухой копипаст и куча рекламы)")
    ad_density: str = Field(description="Субъективный уровень заспамленности рекламой (Низкий, Средний, Высокий)")
    description: str = Field(description="Краткое описание специфики канала (в 2-3 предложениях)")
    recommendation: str = Field(description="Рекомендация: 'Подходит для Nachzehrer', 'Подходит для агрегатора' или 'Для папок и розыгрышей'")

# Схема для пакетного ответа
class BatchAnalysisResponse(BaseModel):
    channels: list[ChannelAnalysis] = Field(description="Список результатов анализа для каждого канала в пакете")

def clean_channel_input(channel: str):
    """Очищает строку канала, возвращает числовой ID (int), инвайт-ссылку или юзернейм (str)"""
    channel = channel.strip()
    if not channel:
        return None
        
    # Если это ссылка вида https://t.me/...
    if channel.startswith("https://t.me/"):
        link_part = channel[13:]
        # Если это инвайт-ссылка
        if link_part.startswith("+") or "joinchat/" in link_part:
            return channel
        # Обычная ссылка на канал
        if "/" in link_part:
            link_part = link_part.split("/")[0]
        return f"@{link_part}"

    # Если это числовой ID (например, -100...)
    if channel.isdigit():
        return int(channel)
    if channel.startswith("-") and channel[1:].isdigit():
        return int(channel)
        
    return channel

def load_channels(filepath: str = "channels.txt") -> list:
    """Загрузка списка каналов из файла с дедупликацией по очищенным значениям"""
    if not os.path.exists(filepath):
        print(f"⚠️ Файл '{filepath}' не найден. Создаю шаблон...")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("# Добавьте сюда юзернеймы, ID или инвайт-ссылки каналов по одному на строку\n")
            f.write("@durov\n")
        return ["@durov"]
    
    channels = []
    seen = set()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            
            cleaned = clean_channel_input(line)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                channels.append(line)
    return channels

async def analyze_batch_with_gemini(batch_data: list, client: genai.Client, semaphore: asyncio.Semaphore) -> list | None:
    """Анализ группы каналов за один запрос к Gemini"""
    async with semaphore:
        system_instruction = """Ты эксперт-аналитик Telegram-каналов. Проанализируй предоставленные посты для группы каналов и подготовь отчет для каждого канала в формате JSON.
Выходной JSON должен строго соответствовать схеме BatchAnalysisResponse и содержать массив результатов для всех переданных каналов.

Очень важно: в поле 'channel' пиши точное имя канала, которое указано в заголовке раздела (например, '@username' или 'https://t.me/...')."""

        prompt = "Проанализируй следующие Telegram-каналы на основе предоставленных последних постов:\n\n"
        for item in batch_data:
            prompt += f"=== КАНАЛ: {item['channel']} ===\n"
            prompt += f"{item['posts_text']}\n"
            prompt += f"=== КОНЕЦ ПОСТОВ КАНАЛА: {item['channel']} ===\n\n"

        for attempt in range(4):
            try:
                response = await client.aio.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=BatchAnalysisResponse,
                        system_instruction=system_instruction,
                        temperature=0.2,
                    )
                )
                if response:
                    # Проверка безопасности
                    if hasattr(response, "candidates") and response.candidates:
                        candidate = response.candidates[0]
                        if hasattr(candidate, "finish_reason") and str(candidate.finish_reason) in ["SAFETY", "RECITATION", "OTHER"]:
                            print(f"   ⚠️ Пакет заблокирован фильтрами безопасности Gemini: {candidate.finish_reason}")
                            return None
                            
                    if response.text:
                        try:
                            data = json.loads(response.text)
                            return data.get("channels", [])
                        except json.JSONDecodeError as json_err:
                            try:
                                clean_text = response.text.replace('```json', '').replace('```', '').strip()
                                data = json.loads(clean_text)
                                return data.get("channels", [])
                            except Exception:
                                print(f"   ❌ Не удалось распарсить пакетный JSON от Gemini. Ответ:\n{response.text}")
                                raise json_err
            except errors.APIError as e:
                err_str = str(e).lower()
                if "429" in err_str or "503" in err_str or "quota" in err_str:
                    wait_time = 15.0 * (attempt + 1)
                    # Ищем точное время ожидания, указанное в ошибке Google
                    match = re.search(r"[Pp]lease retry in ([\d\.]+)s", str(e))
                    if match:
                        try:
                            wait_time = float(match.group(1)) + 1.5
                            print(f"   ⏱️ Обнаружено требование ожидания от Google. Установка паузы: {wait_time:.1f}с...")
                        except ValueError:
                            pass
                    print(f"   ⚠️ Ошибка лимитов Gemini API. Засыпаем на {wait_time:.1f}с... (Попытка {attempt+1}/4)")
                    await asyncio.sleep(wait_time)
                else:
                    print(f"   ❌ Ошибка API Gemini в пакете: {e}")
                    break
            except Exception as e:
                print(f"   ❌ Непредвиденная ошибка при пакетном запросе к Gemini: {e}")
                break
            
            await asyncio.sleep(3)
        return None

async def analyze_single_with_gemini(channel_name: str, posts_text: str, client: genai.Client, semaphore: asyncio.Semaphore) -> dict | None:
    """Резервный поштучный анализ канала, если пакетный упал"""
    async with semaphore:
        system_instruction = """Ты эксперт-аналитик Telegram-каналов. Проанализируй последние посты канала и подготовь краткую выжимку в формате JSON:
{
    "channel": "Юзернейм канала (например, @username)",
    "category": "Конкретное направление (например: Ретродропы, Python-разработка, Листинги)",
    "broad_topic": "Один из основных разделов для группировки: 'Тестнеты' (тестнеты, аирдропы, ноды), 'Промоакции бирж' (торговые турниры, квесты бирж, лаунчпулы), 'Программирование' (программирование, IT, технологии) или 'Другое' (все остальное)",
    "quality_score": "Оценка качества контента от 1 до 10 (где 10 — уникальная альфа/авторский контент, а 1 — сухой копипаст и куча рекламы)",
    "ad_density": "Субъективный уровень заспамленности рекламой (Низкий, Средний, Высокий)",
    "description": "Краткое описание специфики канала (в 2-3 предложениях)",
    "recommendation": "Одна из трех рекомендаций:
        1. 'Подходит для Nachzehrer' (качественный источник тестнетов/аирдропов для рерайта)
        2. 'Подходит для агрегатора' (хорошие общие новости, аналитика или листинги)
        3. 'Для папок и розыгрышей' (низкокачественный канал или взаимный пиар)"
}"""

        prompt = f"=== КАНАЛ: {channel_name} ===\nВот последние посты Telegram-канала для анализа:\n\n{posts_text}"

        for attempt in range(3):
            try:
                response = await client.aio.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ChannelAnalysis,
                        system_instruction=system_instruction,
                        temperature=0.2,
                    )
                )
                if response:
                    if hasattr(response, "candidates") and response.candidates:
                        candidate = response.candidates[0]
                        if hasattr(candidate, "finish_reason") and str(candidate.finish_reason) in ["SAFETY", "RECITATION", "OTHER"]:
                            print(f"   ⚠️ [Резерв] Запрос заблокирован фильтрами безопасности: {candidate.finish_reason}")
                            return None
                    if response.text:
                        try:
                            res = json.loads(response.text)
                            res["channel"] = channel_name
                            return res
                        except json.JSONDecodeError:
                            clean_text = response.text.replace('```json', '').replace('```', '').strip()
                            res = json.loads(clean_text)
                            res["channel"] = channel_name
                            return res
            except errors.APIError as e:
                err_str = str(e).lower()
                if "429" in err_str or "503" in err_str or "quota" in err_str:
                    wait_time = 15.0 * (attempt + 1)
                    # Ищем точное время ожидания, указанное в ошибке Google
                    match = re.search(r"[Pp]lease retry in ([\d\.]+)s", str(e))
                    if match:
                        try:
                            wait_time = float(match.group(1)) + 1.5
                            print(f"   ⏱️ [Резерв] Обнаружено требование ожидания от Google. Установка паузы: {wait_time:.1f}с...")
                        except ValueError:
                            pass
                    print(f"   ⚠️ [Резерв] Ошибка лимитов Gemini API. Засыпаем на {wait_time:.1f}с... (Попытка {attempt+1}/3)")
                    await asyncio.sleep(wait_time)
                else:
                    break
            except Exception:
                break
            await asyncio.sleep(3)
        return None

def print_console_report(results: list):
    """Вывод отчета в консоль, сгруппированного по категориям с проверкой активности"""
    if not results:
        print("\nℹ️ Нет данных для отображения.")
        return

    groups = {
        "Тестнеты": [],
        "Промоакции бирж": [],
        "Программирование": [],
        "Другое": []
    }
    
    for r in results:
        topic = r.get("broad_topic", "Другое")
        if topic not in groups:
            topic = "Другое"
        groups[topic].append(r)

    w_channel = 22
    w_category = 18
    w_score = 8
    w_spam = 10
    w_activity = 26
    w_rec = 26

    for topic_name, items in groups.items():
        if not items:
            continue
            
        items.sort(key=lambda x: x.get("quality_score", 0), reverse=True)
        
        print(f"\n📁 РАЗДЕЛ: {topic_name.upper()} ({len(items)} каналов)")
        
        top = f"┌{'─' * w_channel}┬{'─' * w_category}┬{'─' * w_score}┬{'─' * w_spam}┬{'─' * w_activity}┬{'─' * w_rec}┐"
        header = f"│ {'Канал':<{w_channel-2}} │ {'Направление':<{w_category-2}} │ {'Оценка':<{w_score-2}} │ {'Спам':<{w_spam-2}} │ {'Активность':<{w_activity-2}} │ {'Рекомендация':<{w_rec-2}} │"
        divider = f"├{'─' * w_channel}┼{'─' * w_category}┼{'─' * w_score}┼{'─' * w_spam}┼{'─' * w_activity}┼{'─' * w_rec}┤"
        bottom = f"└{'─' * w_channel}┴{'─' * w_category}┴{'─' * w_score}┴{'─' * w_spam}┴{'─' * w_activity}┴{'─' * w_rec}┘"
        
        print(top)
        print(header)
        print(divider)
        
        for r in items:
            c = r["channel"]
            cat = r["category"]
            sc = f"{r['quality_score']}/10"
            sp = r["ad_density"]
            
            days = r["days_since_last_post"]
            freq = r["posts_per_day"]
            status = r["activity_status"]
            
            if days == 0:
                day_str = "сегодня"
            elif days == 1:
                day_str = "вчера"
            else:
                day_str = f"{days}д. назад"
                
            activity = f"{status} ({day_str}, {freq}/д)"
            rec = r["recommendation"]
            
            if len(c) > w_channel - 2: c = c[:w_channel - 5] + "..."
            if len(cat) > w_category - 2: cat = cat[:w_category - 5] + "..."
            if len(activity) > w_activity - 2: activity = activity[:w_activity - 5] + "..."
            if len(rec) > w_rec - 2: rec = rec[:w_rec - 5] + "..."
            
            print(f"│ {c:<{w_channel-2}} │ {cat:<{w_category-2}} │ {sc:<{w_score-2}} │ {sp:<{w_spam-2}} │ {activity:<{w_activity-2}} │ {rec:<{w_rec-2}} │")
            
        print(bottom)

def save_markdown_report(results: list, filepath: str = "report.md"):
    """Запись сгруппированного Markdown-отчета в файл с проверкой активности"""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    groups = {
        "Тестнеты": [],
        "Промоакции бирж": [],
        "Программирование": [],
        "Другое": []
    }
    
    for r in results:
        topic = r.get("broad_topic", "Другое")
        if topic not in groups:
            topic = "Другое"
        groups[topic].append(r)

    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("# 📊 Отчет по анализу Telegram-каналов\n\n")
            f.write(f"*Дата анализа: {now_str}*\n\n")
            
            f.write("## 📈 Общая статистика по разделам\n\n")
            f.write("| Раздел | Количество каналов | Среднее качество | Активных (пост < 3 дней) |\n")
            f.write("| :--- | :---: | :---: | :---: |\n")
            for topic_name, items in groups.items():
                count = len(items)
                if count > 0:
                    avg_quality = round(sum(i["quality_score"] for i in items) / count, 1)
                    active_count = sum(1 for i in items if i["activity_status"] == "Активен")
                    f.write(f"| **{topic_name}** | {count} | {avg_quality}/10 | {active_count} |\n")
                else:
                    f.write(f"| **{topic_name}** | 0 | - | - |\n")
            f.write("\n---\n\n")

            for topic_name, items in groups.items():
                if not items:
                    continue
                
                items.sort(key=lambda x: x.get("quality_score", 0), reverse=True)
                
                f.write(f"## 📁 Раздел: {topic_name}\n\n")
                f.write("| № | Канал | Направление | Оценка | Спам | Последний пост | Постов/день | Рекомендация | Описание |\n")
                f.write("| :---: | :--- | :--- | :---: | :---: | :--- | :---: | :--- | :--- |\n")
                
                for idx, r in enumerate(items, start=1):
                    days = r["days_since_last_post"]
                    if days == 0:
                        day_str = "сегодня"
                    elif days == 1:
                        day_str = "вчера"
                    else:
                        day_str = f"{days} дн. назад"
                        
                    activity_display = f"{r['activity_status']} ({day_str})"
                    
                    f.write(
                        f"| {idx} | `{r['channel']}` | {r['category']} | **{r['quality_score']}**/10 | {r['ad_density']} | {activity_display} | {r['posts_per_day']} | {r['recommendation']} | {r['description']} |\n"
                    )
                f.write("\n")
            
            f.write("\n*Анализ выполнен с помощью Gemini API и Hydrogram Userbot.*\n")
        print(f"💾 Красивый отчет успешно сохранен в файл: {filepath}")
    except Exception as e:
        print(f"❌ Ошибка при записи файла отчета {filepath}: {e}")

async def main():
    channels_to_process = load_channels("channels.txt")
    if not channels_to_process:
        print("❌ Список каналов в channels.txt пуст.")
        return

    print(f"ℹ️ Загружено уникальных каналов для анализа: {len(channels_to_process)}")

    os.makedirs("sessions", exist_ok=True)

    client = Client(
        name="sessions/userbot",
        api_id=API_ID,
        api_hash=API_HASH,
        workdir="."
    )

    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    gemini_semaphore = asyncio.Semaphore(1)

    gathered_channels = []

    print("\n🚀 Запуск юзербота Hydrogram и сбор постов...")
    async with client:
        print("✅ Юзербот успешно запущен и авторизован!")
        
        for idx, raw_channel in enumerate(channels_to_process, start=1):
            channel_input = clean_channel_input(raw_channel)
            if not channel_input:
                continue
                
            print(f"[{idx}/{len(channels_to_process)}] Сбор данных: {channel_input}")
            
            chat = None
            newly_joined = False

            cleaned_name = raw_channel.strip()
            if cleaned_name.startswith("https://t.me/"):
                cleaned_name = clean_channel_input(cleaned_name)

            if not AUTO_JOIN:
                # Если авто-подписка выключена, просто получаем чат напрямую
                try:
                    chat = await client.get_chat(cleaned_name)
                    print(f"   ℹ️ Получение данных канала (без подписки): {cleaned_name}")
                except Exception as e:
                    print(f"   ❌ Не удалось получить чат {cleaned_name} (возможно, аккаунт не состоит в нем): {e}")
            else:
                # Полная логика подписки и мьюта при AUTO_JOIN=True
                try:
                    # Пытаемся получить чат сначала, чтобы понять, состоим ли мы уже
                    try:
                        chat = await client.get_chat(cleaned_name)
                        print(f"   ℹ️ Аккаунт уже подписан на этот канал")
                    except Exception:
                        pass

                    if not chat:
                        try:
                            chat = await client.join_chat(channel_input)
                            newly_joined = True
                            print(f"   ✅ Успешно подписались на канал")
                        except FloodWait as e:
                            print(f"   ⚠️ Telegram FloodWait при подписке! Засыпаем на {e.value}с...")
                            await asyncio.sleep(e.value)
                            chat = await client.join_chat(channel_input)
                            newly_joined = True
                            print(f"   ✅ Успешно подписались на канал после ожидания FloodWait")
                except RPCError as e:
                    if "USER_ALREADY_PARTICIPANT" in str(e) or "INVITE_HASH_EXPIRED" in str(e):
                        try:
                            cleaned = raw_channel.strip()
                            if cleaned.startswith("https://t.me/"):
                                cleaned = clean_channel_input(cleaned)
                            chat = await client.get_chat(cleaned)
                            print(f"   ℹ️ Аккаунт уже подписан на этот канал")
                        except Exception:
                            pass
                    else:
                        print(f"   ❌ Ошибка подписки на {channel_input}: {e}")
                except Exception as e:
                    print(f"   ❌ Непредвиденная ошибка при подписке на {channel_input}: {e}")

            if chat and type(chat).__name__ == "ChatPreview":
                print(f"   ⚠️ Канал требует одобрения заявки администратором (ChatPreview). Пропускаем.")
                continue

            if not chat:
                try:
                    cleaned_direct = raw_channel.strip()
                    if cleaned_direct.startswith("https://t.me/"):
                        cleaned_direct = clean_channel_input(cleaned_direct)
                    chat = await client.get_chat(cleaned_direct)
                    print(f"   ℹ️ Доступ получен напрямую через get_chat")
                except Exception:
                    pass

            if chat and type(chat).__name__ == "ChatPreview":
                print(f"   ⚠️ Канал требует одобрения заявки администратором (ChatPreview). Пропускаем.")
                continue

            if not chat:
                print(f"   ⚠️ Пропустили {channel_input} из-за отсутствия доступа")
                continue

            # Мьют уведомлений (выполняется ТОЛЬКО для новых подписок при AUTO_JOIN)
            if AUTO_JOIN and newly_joined:
                try:
                    peer = await client.resolve_peer(chat.id)
                    await client.invoke(
                        functions.account.UpdateNotifySettings(
                            peer=types.InputNotifyPeer(peer=peer),
                            settings=types.InputPeerNotifySettings(
                                mute_until=2147483647
                            )
                        )
                    )
                    print(f"   ✅ Уведомления отключены навсегда")
                except FloodWait as e:
                    print(f"   ⚠️ Telegram FloodWait при мьюте! Засыпаем на {e.value}с...")
                    await asyncio.sleep(e.value)
                    try:
                        await client.invoke(
                            functions.account.UpdateNotifySettings(
                                peer=types.InputNotifyPeer(peer=peer),
                                settings=types.InputPeerNotifySettings(
                                    mute_until=2147483647
                                )
                            )
                        )
                        print(f"   ✅ Уведомления отключены навсегда после FloodWait")
                    except Exception as e_retry:
                        print(f"   ⚠️ Не удалось отключить уведомления после ожидания: {e_retry}")
                except Exception as e:
                    print(f"   ⚠️ Не удалось отключить уведомления: {e}")

            # Задержки для защиты аккаунта от спам-фильтров Telegram (выполняются только при AUTO_JOIN)
            if AUTO_JOIN:
                if newly_joined:
                    print(f"   ⏱️ Ожидание {TELEGRAM_JOIN_DELAY}с (защита от флуд-фильтров Telegram)...")
                    await asyncio.sleep(TELEGRAM_JOIN_DELAY)
                else:
                    await asyncio.sleep(0.5)

            # Парсинг постов
            posts = []
            latest_post_date = None
            oldest_post_date = None
            try:
                async for message in client.get_chat_history(chat.id, limit=50):
                    if message.date:
                        if latest_post_date is None:
                            latest_post_date = message.date
                        oldest_post_date = message.date
                    
                    text = message.text or message.caption
                    if text:
                        posts.append(text.strip())
            except Exception as e:
                print(f"   ❌ Ошибка сбора сообщений на {channel_input}: {e}")
                continue

            if not posts:
                print(f"   ⚠️ На канале {channel_input} нет текстовых постов. Пропускаем.")
                continue

            # Расчет активности
            activity_status = "Неактивен"
            posts_per_day = 0.0
            days_since_last_post = 999
            
            if latest_post_date:
                latest_utc = latest_post_date.astimezone(timezone.utc).replace(tzinfo=None)
                oldest_utc = oldest_post_date.astimezone(timezone.utc).replace(tzinfo=None) if oldest_post_date else None
                now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
                
                days_since_last_post = (now_utc - latest_utc).days
                if days_since_last_post < 0:
                    days_since_last_post = 0
                
                if days_since_last_post < 3:
                    activity_status = "Активен"
                elif days_since_last_post <= 14:
                    activity_status = "Малоактивен"
                else:
                    activity_status = "Неактивен"
                    
                if oldest_utc:
                    timespan_days = (latest_utc - oldest_utc).total_seconds() / 86400.0
                    if timespan_days < 0.05:
                        posts_per_day = float(len(posts))
                    else:
                        posts_per_day = round(len(posts) / timespan_days, 1)

            channel_display_name = getattr(chat, "username", None)
            if channel_display_name:
                channel_display_name = f"@{channel_display_name}"
            else:
                channel_display_name = str(channel_input)

            gathered_channels.append({
                "channel_display": channel_display_name,
                "posts_text": "\n---\n".join(posts),
                "activity_status": activity_status,
                "posts_per_day": posts_per_day,
                "days_since_last_post": days_since_last_post,
                "latest_post_date": latest_post_date.strftime("%Y-%m-%d %H:%M") if latest_post_date else "N/A"
            })

    if not gathered_channels:
        print("\n⚠️ Данные каналов не были собраны.")
        return

    print(f"\n🧠 Начинаем пакетный анализ в Gemini. Собрано каналов: {len(gathered_channels)}")
    
    batch_size = 5
    batches = [gathered_channels[i:i + batch_size] for i in range(0, len(gathered_channels), batch_size)]
    results = []

    for b_idx, batch in enumerate(batches, start=1):
        print(f"\n[Пакет {b_idx}/{len(batches)}] Отправка {len(batch)} каналов в Gemini...")
        
        batch_data = [{"channel": item["channel_display"], "posts_text": item["posts_text"]} for item in batch]
        
        batch_results = await analyze_batch_with_gemini(batch_data, gemini_client, gemini_semaphore)
        
        if batch_results:
            print("   ✅ Пакет обработан успешно")
            for item in batch:
                ai_res = None
                # Сперва ищем точное совпадение
                for r in batch_results:
                    r_name = str(r.get("channel", "")).strip().lower().replace("@", "")
                    item_name = str(item["channel_display"]).strip().lower().replace("@", "")
                    if r_name == item_name:
                        ai_res = r
                        break
                
                # Приблизительное
                if not ai_res:
                    for r in batch_results:
                        r_name = str(r.get("channel", "")).strip().lower()
                        item_name = str(item["channel_display"]).strip().lower()
                        if r_name in item_name or item_name in r_name:
                            ai_res = r
                            break
                
                if ai_res:
                    combined = {
                        "channel": item["channel_display"],
                        "category": ai_res.get("category", "N/A"),
                        "broad_topic": ai_res.get("broad_topic", "Другое"),
                        "quality_score": ai_res.get("quality_score", 1),
                        "ad_density": ai_res.get("ad_density", "N/A"),
                        "description": ai_res.get("description", "N/A"),
                        "recommendation": ai_res.get("recommendation", "N/A"),
                        "activity_status": item["activity_status"],
                        "posts_per_day": item["posts_per_day"],
                        "days_since_last_post": item["days_since_last_post"],
                        "latest_post_date": item["latest_post_date"]
                    }
                    results.append(combined)
                else:
                    # Резервный одиночный разбор
                    print(f"   ⚠️ {item['channel_display']} не найден в ответе ИИ. Запуск резервного поштучного анализа...")
                    single_res = await analyze_single_with_gemini(item["channel_display"], item["posts_text"], gemini_client, gemini_semaphore)
                    if single_res:
                        single_res.update({
                            "activity_status": item["activity_status"],
                            "posts_per_day": item["posts_per_day"],
                            "days_since_last_post": item["days_since_last_post"],
                            "latest_post_date": item["latest_post_date"]
                        })
                        results.append(single_res)
        else:
            # Ошибка всего батча -> разбираем по одному
            print("   ❌ Не удалось проанализировать пакет. Переходим к резервному поштучному разбору...")
            for item in batch:
                print(f"   🧠 [Резерв] Анализ {item['channel_display']}...")
                single_res = await analyze_single_with_gemini(item["channel_display"], item["posts_text"], gemini_client, gemini_semaphore)
                if single_res:
                    single_res.update({
                        "activity_status": item["activity_status"],
                        "posts_per_day": item["posts_per_day"],
                        "days_since_last_post": item["days_since_last_post"],
                        "latest_post_date": item["latest_post_date"]
                    })
                    results.append(single_res)
                await asyncio.sleep(GEMINI_DELAY)

        # Пауза между пакетами
        print(f"   ⏱️ Ожидание {GEMINI_DELAY}с перед следующим шагом...")
        await asyncio.sleep(GEMINI_DELAY)

    if results:
        print_console_report(results)
        save_markdown_report(results)
    else:
        print("\n⚠️ Ни один канал не был успешно проанализирован.")

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Скрипт остановлен пользователем.")
        sys.exit(0)
