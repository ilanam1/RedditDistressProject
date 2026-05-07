class ConsoleView:
    """
    אחראי על הדפסות למסך.
    בהמשך אפשר להחליף אותו בדאשבורד.
    """

    @staticmethod
    def show_message(message: str):
        print(message)

    @staticmethod
    def show_success(message: str):
        print(f"[SUCCESS] {message}")

    @staticmethod
    def show_error(message: str):
        print(f"[ERROR] {message}")

    @staticmethod
    def show_progress(current: int, total: int):
        print(f"Progress: {current}/{total}")