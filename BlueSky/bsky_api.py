import requests
import json

class BskyApi():
    def __init__(self):
        with open("bsky_api_settings.json") as f:
            self.settings = json.load(f)
        

    def search_feed(self, query):
        # https://endpoints.bsky.app/#bluesky-app/tag/appbskyfeed/GET/xrpc/app.bsky.feed.searchPostsV2
        url = f"{self.settings['BaseURL']}/xrpc/app.bsky.feed.searchPostsV2"
        url += f"?query={query}&limit=10"

        token = self.get_token()

        headers = {
            "Authorization": f"Bearer {token}"
        }

        response = requests.get(url, headers=headers)
        
        print(response.status_code)

        postslist = []

        if response.status_code == 200:
            for post in response.json()['posts']:
                postslist.append({
                    "PostedBy": post['author']['displayName'],
                    "Handle": post['author']['handle'],
                    "PostedOn": post['record']['createdAt'],
                    "PostText": post['record']['text'],
                    "Likes": post['likeCount'],
                    "Reposts": post['repostCount'],
                    "Replies": post['replyCount']
                })

        return postslist

    def get_token(self):
        url = f"{self.settings['BaseURL']}/xrpc/com.atproto.server.createSession"

        body = {
            "identifier": self.settings["Handle"],
            "password": self.settings["AppPassword"]
        }

        response = requests.post(url, json=body)
        response_d = response.json()
        token = response_d["accessJwt"]

        return token 
