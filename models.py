"""
models.py
---------
SQLAlchemy ORM setup for the chatbot's SQLite database (chathistory.db).
Every conversation turn is persisted here for auditing and analytics.
"""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# ---------------------------------------------------------------------------
# Engine & session factory
# ---------------------------------------------------------------------------
DATABASE_URL = "sqlite:///chathistory.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},  # Required for SQLite + Flask
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


# ---------------------------------------------------------------------------
# ORM model
# ---------------------------------------------------------------------------
class ChatHistory(Base):
    """Stores every (user_message, bot_response) pair with metadata."""

    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    session_id = Column(String(64), nullable=True, index=True)
    user_message = Column(Text, nullable=False)
    bot_response = Column(Text, nullable=False)
    model_name = Column(String(128), nullable=True)
    timestamp = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def to_dict(self) -> dict:
        """Serialize the record to a plain dictionary."""
        return {
            "id": self.id,
            "session_id": self.session_id,
            "user_message": self.user_message,
            "bot_response": self.bot_response,
            "model_name": self.model_name,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }

    def __repr__(self) -> str:
        return (
            f"<ChatHistory id={self.id} session={self.session_id} "
            f"ts={self.timestamp}>"
        )


# ---------------------------------------------------------------------------
# Helper: initialise all tables
# ---------------------------------------------------------------------------
def init_db() -> None:
    """Create all tables defined in Base if they do not already exist."""
    Base.metadata.create_all(bind=engine)
    print("[DB] Tables created / verified successfully.")
