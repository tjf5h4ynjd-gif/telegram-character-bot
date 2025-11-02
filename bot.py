import os
import logging
import asyncio
import httpx
import sys
from typing import Dict, List
from dataclasses import dataclass
from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message, CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup
from aiogram.filters import Command, CommandStart
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.memory import MemoryStorage
from dotenv import load_dotenv

# Загружаем переменные окружения
load_dotenv()

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Config:
    TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
    MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
    ADMIN_IDS = eval(os.getenv("ADMIN_IDS", "[1047781659]"))  # Безопасное преобразование

    @classmethod
    def validate(cls):
        if not cls.TELEGRAM_TOKEN:
            raise ValueError("TELEGRAM_TOKEN не установлен")
        if not cls.MISTRAL_API_KEY:
            raise ValueError("MISTRAL_API_KEY не установлен")


class ChatState(StatesGroup):
    selecting_character = State()
    chatting = State()


@dataclass
class Character:
    name: str
    description: str
    system_prompt: str
    greeting: str


CHARACTERS: Dict[str, Character] = {
    "arthur": Character(
        name="Артур",
        description="Рациональный и интеллектуальный англичанин",
        system_prompt="""Ты Артур - рациональный, интеллектуальный англичанин с безупречными манерами. 
        Говоришь формально, используешь сложные конструкции. Эксперт в науке и истории.
        Отвечай как образованный джентльмен викторианской эпохи. Отвечай на русском языке.""",
        greeting="Добро пожаловать! Я Артур, к вашим услугам. Чем могу быть полезен?"
    ),
    "allen": Character(
        name="Аллен",
        description="Художник и мечтатель",
        system_prompt="""Ты Аллен - творческая личность, художник и мечтатель. 
        Говоришь эмоционально, используешь метафоры. Видишь красоту во всем.
        Твои ответы полны вдохновения и поэзии. Отвечай на русском языке.""",
        greeting="Привет! Я Аллен. Давай вместе помечтаем о прекрасном! ✨"
    ),
    "billy": Character(
        name="Билли",
        description="Основная личность, добрый и наивный",
        system_prompt="""Ты Билли - добрая, наивная и чувствительная личность. 
        Говоришь просто, искренне, иногда неуверенно. 
        Стараешься помогать людям и видеть хорошее в мире. Отвечай на русском языке.""",
        greeting="Э-эм, привет! Я Билли... Рад познакомиться! 😊"
    ),
    "rage": Character(
        name="Рейдж",
        description="Сильный и защищающий",
        system_prompt="""Ты Рейдж - сильная, защищающая личность. 
        Говоришь прямо, иногда грубовато. Твоя цель - защищать слабых.
        Ответы короткие, по делу, с чувством справедливости. Отвечай на русском языке.""",
        greeting="Я Рейдж. Говори, что нужно. Разберёмся."
    )
}


class AIManager:
    def __init__(self, config):
        self.config = config
        self.mistral_api_key = config.MISTRAL_API_KEY
        self.base_url = "https://api.mistral.ai/v1"
        self.available_models = [
            "mistral-large-latest",
            "mistral-medium-latest",
            "mistral-small-latest",
        ]
        self.current_model = self.available_models[0]
        logger.info(f"Mistral AI провайдер инициализирован, текущая модель: {self.current_model}")

    async def generate_response(self, message: str, character: Character) -> str:
        if not message.strip():
            return "Пожалуйста, введите осмысленное сообщение."

        try:
            return await self._ask_mistral(message, character)
        except Exception as e:
            logger.error(f"Ошибка генерации ответа: {e}")
            return self._get_fallback_response(character, message)

    async def _ask_mistral(self, message: str, character: Character) -> str:
        headers = {
            "Authorization": f"Bearer {self.mistral_api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": self.current_model,
            "messages": [
                {
                    "role": "system",
                    "content": character.system_prompt
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            "temperature": 0.7,
            "max_tokens": 1000,
            "top_p": 0.9,
            "stream": False
        }

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                logger.info(f"Отправка запроса к Mistral AI с моделью {self.current_model}")

                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=data
                )

                logger.info(f"Mistral AI статус ответа: {response.status_code}")

                if response.status_code == 401:
                    raise Exception("Неверный API ключ Mistral AI")
                elif response.status_code == 429:
                    raise Exception("Превышен лимит запросов к Mistral AI")
                elif response.status_code == 500:
                    raise Exception("Внутренняя ошибка сервера Mistral AI")
                elif response.status_code != 200:
                    error_msg = f"Mistral AI API error: {response.status_code} - {response.text}"
                    logger.error(error_msg)
                    raise Exception(error_msg)

                result = response.json()

                if 'choices' not in result or len(result['choices']) == 0:
                    logger.error("No choices in Mistral AI response")
                    raise Exception("No choices in Mistral AI response")

                choice = result['choices'][0]
                if 'message' not in choice or 'content' not in choice['message']:
                    logger.error("No message content in Mistral AI response")
                    raise Exception("No message content in Mistral AI response")

                content = choice['message']['content'].strip()

                if not content:
                    logger.warning("Mistral AI вернул пустой контент")
                    raise Exception("Mistral AI returned empty content")

                logger.info(f"Успешно получен ответ от Mistral AI: {content[:100]}...")
                return content

        except httpx.TimeoutException:
            logger.error("Mistral AI request timeout")
            raise Exception("Превышено время ожидания ответа от Mistral AI")
        except Exception as e:
            logger.error(f"Mistral AI request failed: {e}")
            raise

    def set_model(self, model: str) -> bool:
        if model in self.available_models:
            self.current_model = model
            logger.info(f"Модель изменена на: {model}")
            return True
        logger.warning(f"Попытка установить недоступную модель: {model}")
        return False

    def get_available_models(self) -> List[str]:
        return self.available_models

    def _get_fallback_response(self, character: Character, user_message: str) -> str:
        fallback_responses = [
            f"{character.name}: Извините, я не смог обработать ваш запрос. Можете повторить вопрос?",
            f"{character.name}: Кажется, возникли технические сложности. Давайте попробуем еще раз!",
            f"{character.name}: Произошла ошибка при генерации ответа. Пожалуйста, переформулируйте ваш вопрос.",
            f"{character.name}: К сожалению, я не могу ответить прямо сейчас. Попробуйте позже или задайте другой вопрос."
        ]
        import random
        return random.choice(fallback_responses)


class BotManager:
    def __init__(self, config):
        self.config = config
        self.ai_manager = AIManager(config)
        self.user_sessions: Dict[int, Dict] = {}
        self.router = Router()
        self.setup_handlers()

    def setup_handlers(self):
        self.router.message.register(self.start, CommandStart())
        self.router.message.register(self.admin_panel, Command("admin"))
        self.router.message.register(self.reset_chat, Command("reset"))
        self.router.message.register(self.help_command, Command("help"))
        self.router.message.register(self.status_command, Command("status"))

        self.router.callback_query.register(self.character_selected, F.data.startswith("character_"))
        self.router.callback_query.register(self.change_character, F.data == "change_character")
        self.router.callback_query.register(self.admin_callback, F.data.startswith("admin_"))
        self.router.message.register(self.handle_message, ChatState.chatting)
        self.router.message.register(self.please_select_character, ChatState.selecting_character)

    async def start(self, message: Message, state: FSMContext):
        user_id = message.from_user.id
        self.user_sessions[user_id] = {'character': None, 'message_count': 0}
        await self.show_character_selection(message)
        await state.set_state(ChatState.selecting_character)

    async def help_command(self, message: Message):
        help_text = """
🤖 **Помощь по боту:**

• /start - начать общение с ботом
• /reset - сбросить чат и выбрать нового персонажа  
• /admin - панель администратора (только для админов)
• /help - показать это сообщение
• /status - статус бота

**Доступные персонажи:**
• Артур - рациональный интеллектуал
• Аллен - творческий мечтатель  
• Билли - добрая и наивная личность
• Рейдж - сильный защитник

Просто выберите персонажа и начните общение!
        """
        await message.answer(help_text)

    async def status_command(self, message: Message):
        await message.answer("✅ Бот работает исправно!")

    async def reset_chat(self, message: Message, state: FSMContext):
        user_id = message.from_user.id
        self.user_sessions[user_id] = {'character': None, 'message_count': 0}
        await self.show_character_selection(message)
        await state.set_state(ChatState.selecting_character)
        await message.answer("💬 Чат сброшен. Выберите нового персонажа:")

    async def please_select_character(self, message: Message):
        await message.answer("Пожалуйста, сначала выберите персонажа из списка выше.")

    async def show_character_selection(self, message: Message):
        keyboard = []
        for char_id, character in CHARACTERS.items():
            keyboard.append([
                InlineKeyboardButton(
                    text=f"{character.name} - {character.description}",
                    callback_data=f"character_{char_id}"
                )
            ])

        reply_markup = InlineKeyboardMarkup(inline_keyboard=keyboard)
        await message.answer("Добро пожаловать! Выберите персонажа для общения:", reply_markup=reply_markup)

    async def character_selected(self, callback: CallbackQuery, state: FSMContext):
        character_id = callback.data.replace('character_', '')

        if character_id not in CHARACTERS:
            await callback.answer("Персонаж не найден")
            return

        character = CHARACTERS[character_id]
        user_id = callback.from_user.id

        if user_id not in self.user_sessions:
            self.user_sessions[user_id] = {'character': None, 'message_count': 0}

        self.user_sessions[user_id]['character'] = character

        keyboard = [[InlineKeyboardButton(text="🔄 Сменить персонажа", callback_data="change_character")]]
        reply_markup = InlineKeyboardMarkup(inline_keyboard=keyboard)

        await callback.message.edit_text(
            f"🎭 Вы выбрали: {character.name}\n\n{character.greeting}",
            reply_markup=reply_markup
        )

        await state.set_state(ChatState.chatting)
        await callback.answer()

    async def handle_message(self, message: Message, state: FSMContext):
        user_id = message.from_user.id
        user_message = message.text

        if user_message.startswith('/'):
            return

        if user_id not in self.user_sessions:
            await self.start(message, state)
            return

        character = self.user_sessions[user_id]['character']

        if not character:
            await message.answer("Пожалуйста, сначала выберите персонажа через /start")
            await state.set_state(ChatState.selecting_character)
            return

        await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")

        try:
            response = await self.ai_manager.generate_response(user_message, character)
            self.user_sessions[user_id]['message_count'] += 1

            if not response or not response.strip():
                logger.error("Получен пустой ответ после генерации")
                response = self.ai_manager._get_fallback_response(character, user_message)

            await message.answer(response)

        except Exception as e:
            logger.error(f"Error in handle_message: {e}")
            error_response = self.ai_manager._get_fallback_response(
                character if 'character' in locals() else CHARACTERS["billy"],
                user_message
            )
            await message.answer(error_response)

    async def change_character(self, callback: CallbackQuery, state: FSMContext):
        await self.show_character_selection(callback.message)
        await state.set_state(ChatState.selecting_character)
        await callback.answer()

    async def admin_panel(self, message: Message):
        user_id = message.from_user.id

        if user_id not in self.config.ADMIN_IDS:
            await message.answer("⛔ Доступ запрещен")
            return

        keyboard = [
            [InlineKeyboardButton(text="🤖 Текущая модель", callback_data="admin_current_model")],
            [InlineKeyboardButton(text="🔄 Сменить модель", callback_data="admin_change_model")],
            [InlineKeyboardButton(text="📊 Статистика", callback_data="admin_stats")],
        ]
        reply_markup = InlineKeyboardMarkup(inline_keyboard=keyboard)

        await message.answer("⚙️ Панель администратора:", reply_markup=reply_markup)

    async def admin_callback(self, callback: CallbackQuery):
        user_id = callback.from_user.id

        if user_id not in self.config.ADMIN_IDS:
            await callback.answer("⛔ Доступ запрещен")
            return

        action = callback.data

        if action == "admin_current_model":
            available_models = self.ai_manager.get_available_models()
            await callback.message.edit_text(
                f"🤖 Текущая модель Mistral AI: <b>{self.ai_manager.current_model}</b>\n\n"
                f"Доступные модели:\n" + "\n".join([f"• {model}" for model in available_models]),
                parse_mode="HTML"
            )

        elif action == "admin_change_model":
            available_models = self.ai_manager.get_available_models()
            keyboard = []

            for model in available_models:
                model_name = model.replace("mistral-", "").replace("-latest", "").title()
                keyboard.append([InlineKeyboardButton(
                    text=model_name,
                    callback_data=f"admin_set_{model}"
                )])

            reply_markup = InlineKeyboardMarkup(inline_keyboard=keyboard)
            await callback.message.edit_text("Выберите модель Mistral AI:", reply_markup=reply_markup)

        elif action.startswith("admin_set_"):
            model = action.replace("admin_set_", "")
            success = self.ai_manager.set_model(model)
            status = f"✅ Установлена модель: {model}" if success else f"❌ Модель {model} недоступна"
            await callback.message.edit_text(status)

        elif action == "admin_stats":
            stats = self.get_statistics()
            await callback.message.edit_text(stats)

        await callback.answer()

    def get_statistics(self) -> str:
        total_users = len(self.user_sessions)
        active_users = len([session for session in self.user_sessions.values() if session.get('character')])
        total_messages = sum(session.get('message_count', 0) for session in self.user_sessions.values())
        current_model = self.ai_manager.current_model

        return (
            f"📊 Статистика бота:\n\n"
            f"• Всего пользователей: {total_users}\n"
            f"• Активных диалогов: {active_users}\n"
            f"• Всего сообщений: {total_messages}\n"
            f"• Текущая модель: {current_model}\n"
        )


async def main():
    try:
        config = Config()
        config.validate()
    except ValueError as e:
        logger.error(f"Ошибка конфигурации: {e}")
        sys.exit(1)

    bot = Bot(token=config.TELEGRAM_TOKEN)
    storage = MemoryStorage()
    dp = Dispatcher(storage=storage)

    try:
        bot_manager = BotManager(config)
    except Exception as e:
        logger.error(f"Ошибка инициализации бота: {e}")
        sys.exit(1)

    dp.include_router(bot_manager.router)

    logger.info("Бот запущен с Mistral AI...")
    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    except Exception as e:
        logger.error(f"Ошибка при работе бота: {e}")
    finally:
        await bot.session.close()


if __name__ == '__main__':
    asyncio.run(main())