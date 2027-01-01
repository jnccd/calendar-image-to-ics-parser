"""
ICS calendar file generation.

Writes one calendar event per collection day, with a reminder 15 hours ahead.
"""
import uuid
from datetime import datetime

from .badges import TRASH_COLORS

DEFAULT_TIMEZONE = 'Europe/Berlin'
EVENT_START_HOUR = 8
EVENT_END_HOUR = 9
REMINDER_TRIGGER = '-PT15H'


def generate_ics(trash_ids_per_day, output_path, year=2026, timezone=DEFAULT_TIMEZONE):
    """Write calendar events (with reminders) to an ICS file.

    trash_ids_per_day: list of (day, month, [trash_id, ...]) tuples.
    """
    ics = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//TrashCalendar//EN",
           f"X-WR-TIMEZONE:{timezone}"]

    for day, month, trash_ids in trash_ids_per_day:
        if not trash_ids:
            continue
        try:
            date = datetime(year, month, day)
        except ValueError:
            print(f"Warning: Invalid date {day}/{month}/{year}. Skipping.")
            continue

        uid = f"trash-{date.strftime('%Y%m%d')}-{uuid.uuid4()}@local"
        start = date.replace(hour=EVENT_START_HOUR, minute=30).strftime("%Y%m%dT%H%M%S")
        end = date.replace(hour=EVENT_END_HOUR, minute=30).strftime("%Y%m%dT%H%M%S")
        summary = " und ".join(TRASH_COLORS[t]['name'] for t in trash_ids if t in TRASH_COLORS)
        desc = ", ".join(TRASH_COLORS[t]['desc'] for t in trash_ids if t in TRASH_COLORS)

        ics.extend([
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTAMP:{datetime.now().strftime('%Y%m%dT%H%M%S')}Z",
            f"DTSTART:{start}",
            f"DTEND:{end}",
            f"SUMMARY:{summary}",
            f"DESCRIPTION:{desc}",
            "TRANSP:OPAQUE",
            "BEGIN:VALARM",
            "ACTION:DISPLAY",
            f"DESCRIPTION:Reminder (15 hours before, so 17:30): {summary}",
            f"TRIGGER:{REMINDER_TRIGGER}",
            "END:VALARM",
            "END:VEVENT",
        ])

    ics.append("END:VCALENDAR")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(ics))
    print(f"Generated: {output_path}")