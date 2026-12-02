def format_time(running_time: float) -> str:
    """Format a time in seconds as HH:MM:SS."""
    minutes, seconds = divmod(round(running_time), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
