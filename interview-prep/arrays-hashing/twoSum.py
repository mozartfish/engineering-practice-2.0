from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        numMap = dict()

        for k, v in enumerate(nums):
            diff = target - v
            if diff in numMap:
                return [numMap[diff], k]
            else:
                numMap[v] = k
        return [-1, -1]
