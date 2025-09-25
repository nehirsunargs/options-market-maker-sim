from dataclasses import dataclass, field
from itertools import count

_id_gen = count(1)

@dataclass
class Order:
    side: str # buy or sell
    price: float = None 
    quantity: int = 1
    type: str = "limit" # limit or market
    timestamp: float = 0.0
    owner: str = None 
    id: int = field(default_factory=lambda: next(_id_gen))
