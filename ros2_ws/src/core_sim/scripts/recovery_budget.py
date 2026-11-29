"""Bounded separation of geometric preflight corrections from action failures.

A failed safety check never authorizes motion. Both budgets are finite, and the
fleet's existing wall-clock recovery timeout remains active.
"""


def is_geometry_correction(phase, category, reason):
    """True only when a measured geometric preflight (not an action) failed."""
    if category != 'alignment':
        return False
    message = str(reason)
    return (
        phase == 'ENTER' and (
            'ENTER collision monitor lateral envelope outside bay' in message
            or 'ENTER alignment outside envelope' in message
        )
    ) or (
        phase == 'HEADING' and (
            'heading correction still outside entry envelope' in message
            or 'no safe exterior heading correction' in message
        )
    )
