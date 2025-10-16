IPC_SECTIONS = {
    "420": {
        "name": "Cheating and dishonestly inducing delivery of property",
        "meaning": "Deceiving a person and thereby dishonestly inducing them to deliver property, or to make/alter/destroy a valuable security or anything signed or sealed which is capable of being converted into a valuable security.",
        "punishment": "Imprisonment of either description up to 7 years and fine.",
        "nature": {
            "cognizable": True,
            "bailable": False,
            "triable_by": "Magistrate of the First Class"
        },
        "example": "A takes Rs. 50,000 from B promising a job he never intends to provide and disappears after taking the money.",
        "also_see": ["415 (Cheating – definition)", "417 (Punishment for cheating)", "406 (Criminal breach of trust)", "468 (Forgery for purpose of cheating)"]
    }
}


def get_ipc_section(section_no: str):
    return IPC_SECTIONS.get(str(section_no).strip())
