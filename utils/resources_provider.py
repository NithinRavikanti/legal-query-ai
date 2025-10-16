import asyncio
from typing import List, Dict, Any, Optional, Tuple
import httpx
from config import settings


class ResourcesProvider:
    def __init__(self):
        self.nominatim_url = settings.OSM_NOMINATIM_URL.rstrip("/")
        self.overpass_url = settings.OVERPASS_URL.rstrip("/") + "/interpreter" if not settings.OVERPASS_URL.endswith("/interpreter") else settings.OVERPASS_URL
        self.radius = int(getattr(settings, "RESOURCE_SEARCH_RADIUS_METERS", 8000))
        self.limit = int(getattr(settings, "RESOURCE_LIMIT", 5))
        self.country = getattr(settings, "DEFAULT_COUNTRY", "India")
        self.headers = {"User-Agent": getattr(settings, "HTTP_USER_AGENT", "Legal-Assistant/1.0 (+https://example.org)")}

    async def geocode(self, city: Optional[str], state: Optional[str]) -> Optional[Tuple[float, float, str]]:
        if not city and not state:
            return None
        query_parts = [p for p in [city, state, self.country] if p]
        q = ", ".join(query_parts)
        params = {
            "q": q,
            "format": "json",
            "limit": 1,
            "addressdetails": 1,
        }
        async with httpx.AsyncClient(timeout=20, headers=self.headers) as client:
            r = await client.get(f"{self.nominatim_url}/search", params=params)
            r.raise_for_status()
            data = r.json()
            if not data:
                return None
            item = data[0]
            lat = float(item["lat"]) if "lat" in item else None
            lon = float(item["lon"]) if "lon" in item else None
            display_name = item.get("display_name", "")
            if lat is None or lon is None:
                return None
            return lat, lon, display_name

    async def _overpass_query(self, query: str) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=40, headers=self.headers) as client:
            r = await client.post(self.overpass_url, data={"data": query})
            r.raise_for_status()
            return r.json()

    @staticmethod
    def _extract_phone(tags: Dict[str, Any]) -> Optional[str]:
        for k in ("phone", "contact:phone", "contact:mobile", "mobile"):
            if tags.get(k):
                return tags[k]
        return None

    async def find_police(self, lat: float, lon: float, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        lim = limit or self.limit
        query = f"""
        [out:json][timeout:25];
        (
          node(around:{self.radius},{lat},{lon})[amenity=police];
          way(around:{self.radius},{lat},{lon})[amenity=police];
          relation(around:{self.radius},{lat},{lon})[amenity=police];
        );
        out center {lim};
        """
        data = await self._overpass_query(query)
        out = []
        for el in data.get("elements", [])[:lim]:
            tags = el.get("tags", {})
            name = tags.get("name") or "Police Station"
            addr_parts = [tags.get(k) for k in ("addr:street", "addr:city", "addr:state", "addr:postcode") if tags.get(k)]
            address = ", ".join(addr_parts) if addr_parts else None
            phone = self._extract_phone(tags)
            out.append({
                "name": name,
                "address": address,
                "contact": phone,
                "area": tags.get("addr:city") or tags.get("addr:suburb") or tags.get("addr:district"),
                "emergencyNumber": "112",
            })
        return out

    async def find_lawyers(self, lat: float, lon: float, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        lim = limit or self.limit
        query = f"""
        [out:json][timeout:25];
        (
          node(around:{self.radius},{lat},{lon})[office=lawyer];
          way(around:{self.radius},{lat},{lon})[office=lawyer];
          relation(around:{self.radius},{lat},{lon})[office=lawyer];
        );
        out center {lim};
        """
        data = await self._overpass_query(query)
        out = []
        for el in data.get("elements", [])[:lim]:
            tags = el.get("tags", {})
            name = tags.get("name") or "Advocate"
            addr_parts = [tags.get(k) for k in ("addr:street", "addr:city", "addr:state", "addr:postcode") if tags.get(k)]
            address = ", ".join(addr_parts) if addr_parts else None
            phone = self._extract_phone(tags)
            out.append({
                "name": name,
                "specialization": None,
                "experienceYears": None,
                "contact": phone,
                "email": None,
                "rating": None,
            })
        return out

    async def find_resources_for_location(self, city: Optional[str], state: Optional[str], limit: Optional[int] = None) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        geo = await self.geocode(city, state)
        if not geo:
            return None, [], []
        lat, lon, display = geo
        police, lawyers = await asyncio.gather(
            self.find_police(lat, lon, limit=limit),
            self.find_lawyers(lat, lon, limit=limit),
        )
        location_obj = {
            "city": city,
            "state": state,
            "display": display,
            "lat": lat,
            "lon": lon,
        }
        return location_obj, police, lawyers
