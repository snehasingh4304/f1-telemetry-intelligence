from copy import deepcopy


# ============================================================
# CONFIGURATION
# ============================================================

MAX_HISTORY = 10
MAX_RESPONSE_LENGTH = 1500


# ============================================================
# CONVERSATION MEMORY
# ============================================================

class ConversationMemory:

    """
    Maintains lightweight conversational state for
    the F1 AI Race Engineer.

    Stores:
    - Recent user questions
    - Corresponding AI responses
    - Previous query information
    - Current telemetry context
    """

    def __init__(self, max_history=MAX_HISTORY):

        self.max_history = max_history

        self.history = []

        self.current_context = {}

        self.last_query = None

        self.turn_count = 0

    # --------------------------------------------------------
    # 1. ADD CONVERSATION TURN
    # --------------------------------------------------------

    def add_turn(
        self,
        question,
        response,
        query=None
    ):

        self.turn_count += 1

        # Preserve query information.
        query_data = (
            deepcopy(query)
            if query is not None
            else {}
        )

        # Store recent conversation.
        turn = {
            "turn": self.turn_count,
            "question": str(question),
            "response": str(response)[
                :MAX_RESPONSE_LENGTH
            ],
            "query": query_data,
        }

        self.history.append(turn)

        # Maintain a limited history.
        if len(self.history) > self.max_history:

            self.history = self.history[
                -self.max_history:
            ]

        # Update telemetry context only when
        # a recognised query is available.
        if (
            query_data
            and query_data.get("type") != "unknown"
        ):

            self.current_context = deepcopy(
                query_data
            )

            self.last_query = deepcopy(
                query_data
            )

    # --------------------------------------------------------
    # 2. GET CURRENT CONTEXT
    # --------------------------------------------------------

    def get_current_context(self):

        return deepcopy(
            self.current_context
        )

    # --------------------------------------------------------
    # 3. GET LAST QUERY
    # --------------------------------------------------------

    def get_last_query(self):

        if self.last_query is None:
            return None

        return deepcopy(
            self.last_query
        )

    # --------------------------------------------------------
    # 4. GET RECENT HISTORY
    # --------------------------------------------------------

    def get_recent_history(self, limit=None):

        if limit is None:
            limit = self.max_history

        return deepcopy(
            self.history[-limit:]
        )

    # --------------------------------------------------------
    # 5. GET PREVIOUS TURN
    # --------------------------------------------------------

    def get_previous_turn(self):

        if not self.history:
            return None

        return deepcopy(
            self.history[-1]
        )

    # --------------------------------------------------------
    # 6. GET CONVERSATION SUMMARY
    # --------------------------------------------------------

    def get_conversation_summary(self):

        return {
            "total_turns": self.turn_count,
            "stored_turns": len(self.history),
            "current_context": self.get_current_context(),
            "last_query": self.get_last_query(),
        }

    # --------------------------------------------------------
    # 7. RESET CONVERSATION
    # --------------------------------------------------------

    def reset(self):

        self.history.clear()

        self.current_context.clear()

        self.last_query = None

        self.turn_count = 0

        return True