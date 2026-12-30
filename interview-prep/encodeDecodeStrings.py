from typing import List


class Solution:
    def encode(self, strs: List[str]) -> str:
        result = []
        for s in strs:
            result.append(str(len(s)))
            result.append("#")
            result.append(s)
        return "".join(result)

    def decode(self, s: str) -> List[str]:
        result = []
        i = 0

        # find the length of the string
        # stop when we see #
        # move character by character based on the string length to get the entire string
        # add string to the list
        # repeat

        while i < len(s):
            j = i
            while s[j] != "#":
                j += 1
            sLen = int(s[i:j])
            i = j + 1
            j = i + sLen
            result.append(s[i:j])
            i = j

        return result
